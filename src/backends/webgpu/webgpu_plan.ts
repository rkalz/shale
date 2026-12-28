// Compute-pass op graph builder for single-token decode and B<=16 batched prefill.
import { FLAG, QUANT, type SilConfig, type TokenEmbedTable } from '../../core/web_silicon_format.js';
import { awaitGpu } from './webgpu_device.js';
import { PREFILL_BATCH, type LayerBufs, type MatBufs, type MatChunk, type Op, type QkvBuf } from './webgpu_wgsl.js';
import { gpuFreeBuf, gpuUniform, type GpuMem } from './webgpu_weights.js';

export interface PlanInput {
  mem: GpuMem;
  cfg: SilConfig;
  nLayers: number;
  withHead: boolean;
  useKvFp16: boolean;
  b: Record<string, GPUBuffer>;
  W: { layers: LayerBufs[]; rmsFinal?: GPUBuffer; head?: MatBufs };
  P: Record<string, GPUComputePipeline>;
  dyn: GPUBuffer;
  batchDyn: GPUBuffer;
  argDyn: GPUBuffer;
  layerOwnedBuffers: GPUBuffer[][];
  headOwnedBuffers: GPUBuffer[];
  xStride: number;
  qStride: number;
  kvStride: number;
  ffStride: number;
  batchX: GPUBuffer;
  batchXn: GPUBuffer;
  batchQ: GPUBuffer;
  batchK: GPUBuffer;
  batchV: GPUBuffer;
  batchV0: GPUBuffer;
  batchAo: GPUBuffer;
  batchAo2: GPUBuffer | null;
  batchH1: GPUBuffer;
  batchH2: GPUBuffer | null;
}

export interface PlanResult {
  ops: Op[];
  batchOps: Op[];
  layerStart: number[];
  batchLayerStart: number[];
  layerOps: number;
  headLogitsOps: number;
}

const groups4Row = (rows: number): [number, number, number] => {
  const wg = Math.ceil(rows / 4);
  return [Math.min(wg, 65535), Math.ceil(wg / 65535), 1];
};
const groups1Row = (rows: number): [number, number, number] => [Math.min(rows, 65535), Math.ceil(rows / 65535), 1];

export function buildWebGpuPlan(inp: PlanInput): PlanResult {
  const { mem, cfg, b, W, P } = inp;
  const ops: Op[] = [];
  const batchOps: Op[] = [];
  const layerStart: number[] = [];
  const batchLayerStart: number[] = [];
  let curLayer = -1;

  const opTo = (list: Op[], kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void => {
    const bind = mem.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    list.push({ pipeline, bind, groups, kind, layer: curLayer });
  };
  const op = (kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void => {
    opTo(ops, kind, pipeline, entries, groups);
  };
  const bop = (kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void => {
    opTo(batchOps, kind, pipeline, entries, groups);
  };

  const gemv = (kind: string, chunks: MatBufs, xBuf: GPUBuffer, yBuf: GPUBuffer, accum = false): void => {
    for (const c of chunks) {
      const u = gpuUniform(mem, [c.rows, c.cols, c.pcols, accum ? 1 : 0, c.rowOff, 0, 0, 0]);
      const entries = c.qt === QUANT.FP32 ? [u, xBuf, c.w!, yBuf] : [u, xBuf, c.qs!, c.sc!, yBuf];
      op(kind, P[c.qt], entries, groups4Row(c.rows));
    }
  };
  const gemvQkv = (wb: QkvBuf, xBuf: GPUBuffer, qBuf: GPUBuffer, kBuf: GPUBuffer, vBuf: GPUBuffer): void => {
    const totRows = cfg.qDim + 2 * cfg.kvDim;
    const u = gpuUniform(mem, [cfg.qDim, cfg.kvDim, wb.cols, wb.pcols]);
    const entries = wb.qt === QUANT.FP32
      ? [u, xBuf, wb.w!, qBuf, kBuf, vBuf]
      : [u, xBuf, wb.qs!, wb.sc!, qBuf, kBuf, vBuf];
    op('Wqkv', P[`qkv_${wb.qt}`], entries, groups4Row(totRows));
  };
  const gemvFfnGlu = (wb1: MatChunk, wb3: MatChunk, xBuf: GPUBuffer, yBuf: GPUBuffer, siluMode: number): void => {
    const u = gpuUniform(mem, [wb1.rows, wb1.cols, wb1.pcols, siluMode]);
    const entries = wb1.qt === QUANT.FP32
      ? [u, xBuf, wb1.w!, wb3.w!, yBuf]
      : [u, xBuf, wb1.qs!, wb1.sc!, wb3.qs!, wb3.sc!, yBuf];
    op('FFN', P[`ffn_${wb1.qt}`], entries, groups4Row(wb1.rows));
  };
  const rms = (xBuf: GPUBuffer, wBuf: GPUBuffer, oBuf: GPUBuffer, n: number): void => {
    op('RMS', P.rms, [gpuUniform(mem, [n, { f: cfg.rmsEps }, 0, 0]), xBuf, wBuf, oBuf], [1, 1, 1]);
  };

  const gemmBatch = (kind: string, chunks: MatBufs, xBuf: GPUBuffer, xSt: number, yBuf: GPUBuffer, ySt: number, accum = false): void => {
    for (const c of chunks) {
      const u = gpuUniform(mem, [c.rows, c.cols, c.pcols, accum ? 1 : 0, c.rowOff, xSt, ySt, 0]);
      const entries = c.qt === QUANT.FP32 ? [u, inp.batchDyn, xBuf, c.w!, yBuf] : [u, inp.batchDyn, xBuf, c.qs!, c.sc!, yBuf];
      bop(kind, P[`gb_${c.qt}`], entries, groups1Row(c.rows));
    }
  };
  const gemmQkvBatch = (wb: QkvBuf, xBuf: GPUBuffer, qBuf: GPUBuffer, kBuf: GPUBuffer, vBuf: GPUBuffer): void => {
    const totRows = cfg.qDim + 2 * cfg.kvDim;
    const u = gpuUniform(mem, [cfg.qDim, cfg.kvDim, wb.cols, wb.pcols, inp.xStride, inp.qStride, inp.kvStride, 0]);
    const entries = wb.qt === QUANT.FP32
      ? [u, inp.batchDyn, xBuf, wb.w!, qBuf, kBuf, vBuf]
      : [u, inp.batchDyn, xBuf, wb.qs!, wb.sc!, qBuf, kBuf, vBuf];
    bop('Wqkv', P[`qkvb_${wb.qt}`], entries, groups1Row(totRows));
  };
  const gemmFfnBatch = (wb1: MatChunk, wb3: MatChunk, xBuf: GPUBuffer, yBuf: GPUBuffer, siluMode: number): void => {
    const u = gpuUniform(mem, [wb1.rows, wb1.cols, wb1.pcols, siluMode, inp.xStride, inp.ffStride, 0, 0]);
    const entries = wb1.qt === QUANT.FP32
      ? [u, inp.batchDyn, xBuf, wb1.w!, wb3.w!, yBuf]
      : [u, inp.batchDyn, xBuf, wb1.qs!, wb1.sc!, wb3.qs!, wb3.sc!, yBuf];
    bop('FFN', P[`ffnb_${wb1.qt}`], entries, groups1Row(wb1.rows));
  };
  const rmsBatch = (xBuf: GPUBuffer, wBuf: GPUBuffer, oBuf: GPUBuffer, n: number, stride: number): void => {
    bop('RMS', P.rmsb, [
      gpuUniform(mem, [n, stride, { f: cfg.rmsEps }, 0]),
      inp.batchDyn, xBuf, wBuf, oBuf,
    ], [PREFILL_BATCH, 1, 1]);
  };

  const siluMode = (cfg.flags & FLAG.SILU) ? 1 : 0;
  const qknorm = (cfg.flags & FLAG.QKNORM) ? 1 : 0;
  const kvWorkItems = inp.useKvFp16 ? (cfg.kvDim >>> 1) : cfg.kvDim;
  const ropeThreads = cfg.nHeads + cfg.nKvHeads + kvWorkItems;
  const ropeGroups = Math.ceil(ropeThreads / 64);

  for (let l = 0; l < inp.nLayers; l++) {
    curLayer = l;
    mem.trackTarget = inp.layerOwnedBuffers[l];
    layerStart.push(ops.length);
    batchLayerStart.push(batchOps.length);
    const wl = W.layers[l], layerOff = l * cfg.maxSeq * cfg.kvDim;
    const vres = (cfg.flags & FLAG.VRES) ? (l === 0 ? 1 : 2) : 0;
    const invSqrtHd = 1 / Math.fround(Math.sqrt(cfg.headDim));

    rms(b.x, wl.rmsAtt, b.xn, cfg.dModel);
    gemvQkv(wl.wqkv, b.xn, b.q, b.k, b.v);
    op('RoPE', P.ropeKv, [
      gpuUniform(mem, [cfg.nHeads, cfg.nKvHeads, cfg.headDim, qknorm, { f: cfg.rmsEps }, cfg.maxSeq, layerOff, vres]),
      inp.dyn, b.q, b.k, b.v, b.v0, b.rcos, b.rsin, b.kc, b.vc,
    ], [ropeGroups, 1, 1]);
    op('Attn', P.att, [
      gpuUniform(mem, [cfg.nHeads, cfg.nKvHeads, cfg.headDim, cfg.maxSeq, layerOff, { f: invSqrtHd }, 0, 0]),
      inp.dyn, b.q, b.kc, b.vc, b.ao,
    ], [cfg.nHeads, 1, 1]);
    let woIn = b.ao;
    if (cfg.subln) { rms(b.ao, wl.rmsSubAtt!, b.ao2, cfg.qDim); woIn = b.ao2; }
    gemv('Wo', wl.wo, woIn, b.x, true);

    rms(b.x, wl.rmsFfn, b.xn, cfg.dModel);
    gemvFfnGlu(wl.w1, wl.w3, b.xn, b.h1, siluMode);
    let w2In = b.h1;
    if (cfg.subln) { rms(b.h1, wl.rmsSubFfn!, b.h2, cfg.dFf); w2In = b.h2; }
    gemv('W2', wl.w2, w2In, b.x, true);

    rmsBatch(inp.batchX, wl.rmsAtt, inp.batchXn, cfg.dModel, inp.xStride);
    gemmQkvBatch(wl.wqkv, inp.batchXn, inp.batchQ, inp.batchK, inp.batchV);
    bop('RoPE', P.ropeKvb, [
      gpuUniform(mem, [cfg.nHeads, cfg.nKvHeads, cfg.headDim, qknorm, { f: cfg.rmsEps }, cfg.maxSeq, layerOff, vres, inp.qStride, inp.kvStride, 0, 0]),
      inp.batchDyn, inp.batchQ, inp.batchK, inp.batchV, inp.batchV0, b.rcos, b.rsin, b.kc, b.vc,
    ], [ropeGroups, PREFILL_BATCH, 1]);
    bop('Attn', P.attb, [
      gpuUniform(mem, [cfg.nHeads, cfg.nKvHeads, cfg.headDim, cfg.maxSeq, layerOff, { f: invSqrtHd }, inp.qStride, 0]),
      inp.batchDyn, inp.batchQ, b.kc, b.vc, inp.batchAo,
    ], [cfg.nHeads, PREFILL_BATCH, 1]);
    let bWoIn = inp.batchAo;
    if (cfg.subln) {
      rmsBatch(inp.batchAo, wl.rmsSubAtt!, inp.batchAo2!, cfg.qDim, inp.qStride);
      bWoIn = inp.batchAo2!;
    }
    gemmBatch('Wo', wl.wo, bWoIn, inp.qStride, inp.batchX, inp.xStride, true);

    rmsBatch(inp.batchX, wl.rmsFfn, inp.batchXn, cfg.dModel, inp.xStride);
    gemmFfnBatch(wl.w1, wl.w3, inp.batchXn, inp.batchH1, siluMode);
    let bW2In = inp.batchH1;
    if (cfg.subln) {
      rmsBatch(inp.batchH1, wl.rmsSubFfn!, inp.batchH2!, cfg.dFf, inp.ffStride);
      bW2In = inp.batchH2!;
    }
    gemmBatch('W2', wl.w2, bW2In, inp.ffStride, inp.batchX, inp.xStride, true);
  }
  const layerOps = ops.length;
  layerStart.push(layerOps);
  batchLayerStart.push(batchOps.length);
  curLayer = -1;
  let headLogitsOps = layerOps;
  if (inp.withHead) {
    mem.trackTarget = inp.headOwnedBuffers;
    rms(b.x, W.rmsFinal!, b.xn, cfg.dModel);
    gemv('LMH', W.head!, b.xn, b.logits, false);
    headLogitsOps = ops.length;
    const softcap = (cfg.flags & FLAG.SOFTCAP) ? 1 : 0;
    op('Arg', P.arg, [
      gpuUniform(mem, [cfg.vocab, softcap, 0, 0]),
      inp.argDyn, b.logits, b.recent, b.argOut,
    ], [1, 1, 1]);
  }
  mem.trackTarget = null;
  return { ops, batchOps, layerStart, batchLayerStart, layerOps, headLogitsOps };
}

export interface PrefillChunkHost {
  mem: GpuMem;
  cfg: SilConfig;
  embTable: TokenEmbedTable;
  xStride: number;
  kvStride: number;
  batchX: GPUBuffer;
  batchV0: GPUBuffer;
  batchDyn: GPUBuffer;
  batchDynScratch: Uint32Array<ArrayBuffer>;
  batchXHostScratch: Float32Array;
  batchOps: Op[];
  batchLayerStart: number[];
  pipeOut: [GPUBuffer | null, GPUBuffer | null];
  pipeCap: number;
}

export function submitWebGpuPrefillChunk(
  host: PrefillChunkHost,
  slot: 0 | 1,
  tokens: ArrayLike<number>,
  tokOffset: number,
  count: number,
  startPos: number,
  l1: number,
): { promise: Promise<void>; readAndUnmap: () => Float32Array } {
  const { mem, cfg } = host;
  const dev = mem.device;
  const vres = !!(cfg.flags & FLAG.VRES);
  if (host.pipeCap < count || !host.pipeOut[0] || !host.pipeOut[1]) {
    const cap = Math.max(16, count);
    const outBytes = Math.max(16, cap * (cfg.dModel + (vres ? cfg.kvDim : 0)) * 4);
    for (const old of host.pipeOut) if (old) gpuFreeBuf(mem, old);
    const mk = (size: number, label: string): GPUBuffer => {
      const actual = Math.max(16, size);
      const b = dev.createBuffer({ size: actual, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label });
      mem.allocatedBuffers.push(b); mem.bufferSizes.set(b, actual); mem.gpuBytes += actual;
      return b;
    };
    host.pipeOut = [mk(outBytes, 'pipe_out0'), mk(outBytes, 'pipe_out1')];
    host.pipeCap = cap;
  }
  const stage = host.pipeOut[slot]!, xBytes = cfg.dModel * 4, v0Bytes = cfg.kvDim * 4;
  const strideBytes = xBytes + (vres ? v0Bytes : 0), upToBatch = host.batchLayerStart[l1], q = dev.queue;
  for (let off = 0; off < count; off += PREFILL_BATCH) {
    const bCnt = Math.min(PREFILL_BATCH, count - off), buf = host.batchXHostScratch;
    for (let i = 0; i < bCnt; i++) {
      const base = i * host.xStride;
      host.embTable.row(tokens[tokOffset + off + i], buf.subarray(base, base + cfg.dModel));
      if (host.xStride > cfg.dModel) buf.fill(0, base + cfg.dModel, base + host.xStride);
    }
    q.writeBuffer(host.batchX, 0, buf.buffer as ArrayBuffer, 0, bCnt * host.xStride * 4);
    host.batchDynScratch[0] = Math.min(Math.max(startPos + off, 0), cfg.maxSeq - 1);
    host.batchDynScratch[1] = bCnt >>> 0;
    q.writeBuffer(host.batchDyn, 0, host.batchDynScratch);
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    for (let opIdx = 0; opIdx < upToBatch; opIdx++) {
      const op = host.batchOps[opIdx];
      pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups);
    }
    pass.end();
    for (let i = 0; i < bCnt; i++) {
      const dstBase = (off + i) * strideBytes;
      enc.copyBufferToBuffer(host.batchX, i * host.xStride * 4, stage, dstBase, xBytes);
      if (vres) enc.copyBufferToBuffer(host.batchV0, i * host.kvStride * 4, stage, dstBase + xBytes, v0Bytes);
    }
    q.submit([enc.finish()]);
  }
  const totalOutBytes = count * strideBytes;
  const promise = awaitGpu(dev, stage.mapAsync(GPUMapMode.READ, 0, totalOutBytes));
  return {
    promise,
    readAndUnmap: (): Float32Array => {
      const copy = new Float32Array(stage.getMappedRange(0, totalOutBytes).slice(0));
      stage.unmap();
      return copy;
    },
  };
}
