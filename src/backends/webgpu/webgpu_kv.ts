// WebGPU KV-cache migration helpers (with KV-FP16 conversion) and 10-bucket decode profiler.
import { FLAG, fp32ToFp16Bits, type SilConfig, type TokenEmbedTable } from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type ProfileResult } from '../web_backend.js';
import { awaitGpu } from './webgpu_device.js';
import { MAX_BURST_STEPS, MAX_GPU_EMB_BYTES, USAGE_UNIFORM, type Op } from './webgpu_wgsl.js';
import { gpuAllocBuf, gpuUniform, gpuUpload, type GpuMem } from './webgpu_weights.js';

let kvFp16Lut: Float32Array | null = null;
function getKvFp16Lut(): Float32Array {
  if (kvFp16Lut) return kvFp16Lut;
  const lut = new Float32Array(65536);
  const u = new Uint32Array(1), f = new Float32Array(u.buffer);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    let exp = (h >>> 10) & 0x1f;
    let mant = h & 0x03ff;
    if (exp === 0) {
      if (mant === 0) u[0] = sign >>> 0;
      else {
        exp = 1;
        while ((mant & 0x0400) === 0) { mant <<= 1; exp--; }
        u[0] = (sign | ((exp + 112) << 23) | ((mant & 0x03ff) << 13)) >>> 0;
      }
    } else if (exp === 31) {
      u[0] = (sign | 0x7f800000 | (mant << 13)) >>> 0;
    } else {
      u[0] = (sign | ((exp + 112) << 23) | (mant << 13)) >>> 0;
    }
    lut[h] = f[0];
  }
  kvFp16Lut = lut;
  return lut;
}

export async function readWebGpuKvRange(
  device: GPUDevice,
  cfg: SilConfig,
  useKvFp16: boolean,
  kc: GPUBuffer,
  vc: GPUBuffer,
  l0: number,
  l1: number,
  startPos: number,
  count: number,
): Promise<Float32Array> {
  const nL = Math.max(0, l1 - l0);
  if (nL === 0 || count <= 0) return new Float32Array(0);
  const elemBytes = useKvFp16 ? 2 : 4;
  const sliceBytes = count * cfg.kvDim * elemBytes;
  const layerStrideBytes = cfg.maxSeq * cfg.kvDim * elemBytes;
  const posOffBytes = startPos * cfg.kvDim * elemBytes;
  const totalBytes = nL * 2 * sliceBytes;
  const stage = device.createBuffer({ size: Math.max(16, totalBytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  for (let i = 0; i < nL; i++) {
    const srcOff = (l0 + i) * layerStrideBytes + posOffBytes;
    const dstOff = i * 2 * sliceBytes;
    enc.copyBufferToBuffer(kc, srcOff, stage, dstOff, sliceBytes);
    enc.copyBufferToBuffer(vc, srcOff, stage, dstOff + sliceBytes, sliceBytes);
  }
  device.queue.submit([enc.finish()]);
  await awaitGpu(device, stage.mapAsync(GPUMapMode.READ, 0, totalBytes));
  let outF32: Float32Array;
  if (useKvFp16) {
    const raw16 = new Uint16Array(stage.getMappedRange(0, totalBytes));
    outF32 = new Float32Array(raw16.length);
    const lut = getKvFp16Lut();
    for (let i = 0; i < raw16.length; i++) outF32[i] = lut[raw16[i]];
  } else {
    outF32 = new Float32Array(stage.getMappedRange(0, totalBytes).slice(0));
  }
  stage.unmap();
  stage.destroy();
  return outF32;
}

export function writeWebGpuKvSlice(
  device: GPUDevice,
  cfg: SilConfig,
  useKvFp16: boolean,
  kc: GPUBuffer,
  vc: GPUBuffer,
  layer: number,
  startPos: number,
  count: number,
  k: Float32Array,
  v: Float32Array,
): void {
  if (count <= 0) return;
  const elems = count * cfg.kvDim;
  if (useKvFp16) {
    const off = (layer * cfg.maxSeq + startPos) * cfg.kvDim * 2;
    const k16 = new Uint16Array(elems), v16 = new Uint16Array(elems);
    for (let i = 0; i < elems; i++) {
      k16[i] = fp32ToFp16Bits(k[i]);
      v16[i] = fp32ToFp16Bits(v[i]);
    }
    device.queue.writeBuffer(kc, off, k16.buffer, 0, k16.byteLength);
    device.queue.writeBuffer(vc, off, v16.buffer, 0, v16.byteLength);
    return;
  }
  const off = (layer * cfg.maxSeq + startPos) * cfg.kvDim * 4;
  const bytes = elems * 4;
  device.queue.writeBuffer(kc, off, k.buffer as ArrayBuffer, k.byteOffset, bytes);
  device.queue.writeBuffer(vc, off, v.buffer as ArrayBuffer, v.byteOffset, bytes);
}

export interface ProfileHost {
  device: GPUDevice;
  cfg: SilConfig;
  b: Record<string, GPUBuffer>;
  ops: Op[];
  layerStart: number[];
  dyn: GPUBuffer;
  dynScratch: Uint32Array<ArrayBuffer>;
  readback: GPUBuffer;
  xStride: number;
  kvStride: number;
  setArgDyn(outSlot: number): void;
  setX(x: Float32Array): void;
  readU32(): Promise<number>;
}

export async function profileWebGpuSegment(
  host: ProfileHost,
  o: { x: Float32Array; pos: number; l0: number; l1: number; head: boolean },
): Promise<ProfileResult> {
  const { device: dev, cfg: c, b } = host;
  const vres = !!(c.flags & FLAG.VRES);
  if (o.head) host.setArgDyn(0);
  const from = host.layerStart[o.l0], to = o.head ? host.ops.length : host.layerStart[o.l1];
  const slice = host.ops.slice(from, to), n = slice.length;
  const nL = Math.max(0, o.l1 - o.l0);
  const approxWeights = nL * (2 * c.dModel * c.qDim + 2 * c.dModel * c.kvDim + 3 * c.dModel * c.dFf) + (o.head ? c.dModel * c.vocab : 0);

  const embReps = Math.max(1, Math.min(64, Math.round(2_000_000 / Math.max(256, c.dModel))));
  host.dynScratch[0] = Math.min(Math.max(o.pos, 0), c.maxSeq - 1);
  const tEmb0 = performance.now();
  for (let r = 0; r < embReps; r++) {
    host.setX(o.x);
    dev.queue.writeBuffer(host.dyn, 0, host.dynScratch);
  }
  const embMs = (performance.now() - tEmb0) / embReps;

  const xBytes = host.xStride * 4, v0Bytes = host.kvStride * 4;
  const xSave = dev.createBuffer({ size: Math.max(16, xBytes), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const v0Save = vres ? dev.createBuffer({ size: Math.max(16, v0Bytes), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }) : null;
  {
    const encInit = dev.createCommandEncoder();
    encInit.copyBufferToBuffer(b.x, 0, xSave, 0, xBytes);
    if (v0Save) encInit.copyBufferToBuffer(b.v0, 0, v0Save, 0, v0Bytes);
    dev.queue.submit([encInit.finish()]);
  }

  const ms = new Float64Array(n);
  let method: string;
  if (n > 0 && dev.features.has('timestamp-query') && 2 * n <= 4096) {
    const maxSlotsR = Math.max(1, Math.floor(4096 / (2 * n)));
    const reps = Math.max(1, Math.min(32, maxSlotsR, Math.round(60_000_000 / Math.max(1, approxWeights))));
    const qCount = 2 * n * reps;
    method = reps > 1 ? `gpu-timestamp(${reps}x)` : 'gpu-timestamp';
    const qs = dev.createQuerySet({ type: 'timestamp', count: qCount });
    const resolve = dev.createBuffer({ size: 8 * qCount, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const out = dev.createBuffer({ size: 8 * qCount, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    for (let r = 0; r < reps; r++) {
      if (r > 0) {
        enc.copyBufferToBuffer(xSave, 0, b.x, 0, xBytes);
        if (v0Save) enc.copyBufferToBuffer(v0Save, 0, b.v0, 0, v0Bytes);
      }
      const base = 2 * r * n;
      slice.forEach((op, i) => {
        const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: base + 2 * i, endOfPassWriteIndex: base + 2 * i + 1 } });
        pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups); pass.end();
      });
    }
    enc.resolveQuerySet(qs, 0, qCount, resolve, 0);
    enc.copyBufferToBuffer(resolve, 0, out, 0, 8 * qCount);
    if (o.head) enc.copyBufferToBuffer(b.argOut, 0, host.readback, 0, 4);
    dev.queue.submit([enc.finish()]);
    await awaitGpu(dev, out.mapAsync(GPUMapMode.READ));
    const t = new BigUint64Array(out.getMappedRange().slice(0));
    out.unmap();
    for (let r = 0; r < reps; r++) {
      const base = 2 * r * n;
      for (let i = 0; i < n; i++) {
        const dt = t[base + 2 * i + 1] >= t[base + 2 * i] ? Number(t[base + 2 * i + 1] - t[base + 2 * i]) / 1e6 : 0;
        ms[i] += dt / reps;
      }
    }
    qs.destroy(); resolve.destroy(); out.destroy();
  } else if (n > 0) {
    const reps = Math.max(1, Math.min(64, Math.round(80_000_000 / Math.max(1, approxWeights))));
    method = `gpu-wallclock(${reps}x)`;
    {
      const encWarm = dev.createCommandEncoder();
      const pass = encWarm.beginComputePass();
      for (const op of slice) { pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups); }
      pass.end();
      dev.queue.submit([encWarm.finish()]);
      await awaitGpu(dev, dev.queue.onSubmittedWorkDone());
    }
    let fenceMs = 0;
    const fenceTrials = 4;
    const f0 = performance.now();
    for (let f = 0; f < fenceTrials; f++) {
      const ef = dev.createCommandEncoder();
      ef.copyBufferToBuffer(xSave, 0, b.x, 0, 16);
      dev.queue.submit([ef.finish()]);
      await awaitGpu(dev, dev.queue.onSubmittedWorkDone());
    }
    fenceMs = (performance.now() - f0) / fenceTrials;

    const byBucket = new Map<string, number[]>();
    slice.forEach((op, idx) => {
      let arr = byBucket.get(op.kind);
      if (!arr) { arr = []; byBucket.set(op.kind, arr); }
      arr.push(idx);
    });
    for (const [, indices] of byBucket) {
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(xSave, 0, b.x, 0, xBytes);
      const pass = enc.beginComputePass();
      for (let r = 0; r < reps; r++) {
        for (const idx of indices) {
          const op = slice[idx];
          pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups);
        }
      }
      pass.end();
      const s = performance.now();
      dev.queue.submit([enc.finish()]);
      await awaitGpu(dev, dev.queue.onSubmittedWorkDone());
      const bucketMs = Math.max(0, (performance.now() - s - fenceMs) / reps);
      const perOp = bucketMs / indices.length;
      for (const idx of indices) ms[idx] = perOp;
    }

    const encClean = dev.createCommandEncoder();
    encClean.copyBufferToBuffer(xSave, 0, b.x, 0, xBytes);
    if (v0Save) encClean.copyBufferToBuffer(v0Save, 0, b.v0, 0, v0Bytes);
    const passClean = encClean.beginComputePass();
    for (const op of slice) { passClean.setPipeline(op.pipeline); passClean.setBindGroup(0, op.bind); passClean.dispatchWorkgroups(...op.groups); }
    passClean.end();
    if (o.head) encClean.copyBufferToBuffer(b.argOut, 0, host.readback, 0, 4);
    dev.queue.submit([encClean.finish()]);
    await awaitGpu(dev, dev.queue.onSubmittedWorkDone());
  } else {
    method = 'gpu-wallclock';
  }
  xSave.destroy();
  v0Save?.destroy();

  let argHostReadMs = 0;
  if (o.head) {
    const tRead0 = performance.now();
    await host.readU32();
    argHostReadMs = performance.now() - tRead0;
  }

  const byKind: Record<string, { ms: number; count: number }> = {};
  for (const k of DECODE_PROF_KEYS) byKind[k] = { ms: 0, count: 0 };
  byKind.Emb = { ms: embMs, count: 1 };

  const perLayer: number[] = new Array(Math.max(0, o.l1 - o.l0)).fill(0);
  let gpuTotal = 0;
  slice.forEach((op, i) => {
    const k = (byKind[op.kind] ??= { ms: 0, count: 0 });
    k.ms += ms[i]; k.count++; gpuTotal += ms[i];
    if (op.layer >= o.l0 && op.layer < o.l1) perLayer[op.layer - o.l0] += ms[i];
  });
  if (o.head) {
    byKind.Arg.ms += argHostReadMs;
    if (byKind.Arg.count === 0) byKind.Arg.count = 1;
  }
  const total = embMs + gpuTotal + argHostReadMs;
  return { method, byKind, perLayer, totalMs: total, gpuMs: gpuTotal, cpuMs: embMs + argHostReadMs };
}

export interface BurstBuffers {
  burstEmb: GPUBuffer;
  burstStepDyn: GPUBuffer;
  burstPosStaging: GPUBuffer;
  burstArgStaging: GPUBuffer;
  burstStepStaging: GPUBuffer;
  burstEmbedBind: GPUBindGroup;
}

export function initWebGpuBurstBuffers(
  mem: GpuMem,
  cfg: SilConfig,
  embTable: TokenEmbedTable,
  embStepPipe: GPUComputePipeline,
  argOut: GPUBuffer,
  xBuf: GPUBuffer,
): BurstBuffers | null {
  if (embTable.byteLength > MAX_GPU_EMB_BYTES || embTable.byteLength > mem.maxBindingBytes) return null;
  mem.trackTarget = null;
  const isF16 = embTable.isFp16 ? 1 : 0;
  const burstEmb = isF16 ? gpuUpload(mem, embTable.f16!, 'burst_emb_f16') : gpuUpload(mem, embTable.f32!, 'burst_emb_f32');
  const burstStepDyn = gpuAllocBuf(mem, 16, USAGE_UNIFORM, 'burst_step_dyn');
  const burstPosStaging = gpuAllocBuf(mem, MAX_BURST_STEPS * 16, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'burst_pos_stg');
  const burstArgStaging = gpuAllocBuf(mem, MAX_BURST_STEPS * 16, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'burst_arg_stg');
  const burstStepStaging = gpuAllocBuf(mem, MAX_BURST_STEPS * 16, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'burst_step_stg');
  const argStg = new Uint32Array(MAX_BURST_STEPS * 4), stepStg = new Uint32Array(MAX_BURST_STEPS * 4);
  for (let s = 0; s < MAX_BURST_STEPS; s++) { argStg[s * 4] = s; stepStg[s * 4] = Math.max(0, s - 1); }
  mem.device.queue.writeBuffer(burstArgStaging, 0, argStg);
  mem.device.queue.writeBuffer(burstStepStaging, 0, stepStg);
  const stepParams = gpuUniform(mem, [cfg.dModel, cfg.vocab, isF16, 0]);
  const burstEmbedBind = mem.device.createBindGroup({
    layout: embStepPipe.getBindGroupLayout(0),
    entries: [stepParams, burstStepDyn, burstEmb, argOut, xBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  return { burstEmb, burstStepDyn, burstPosStaging, burstArgStaging, burstStepStaging, burstEmbedBind };
}

export interface BurstHost {
  device: GPUDevice;
  cfg: SilConfig;
  b: Record<string, GPUBuffer>;
  ops: Op[];
  dyn: GPUBuffer;
  argDyn: GPUBuffer;
  readback: GPUBuffer;
  embStepPipe: GPUComputePipeline;
  burstEmbedBind: GPUBindGroup;
  burstStepDyn: GPUBuffer;
  burstPosStaging: GPUBuffer;
  burstArgStaging: GPUBuffer;
  burstStepStaging: GPUBuffer;
  embed(token: number): Float32Array;
  setX(x: Float32Array): void;
  markArgDynDirty(): void;
}

export async function runWebGpuBurst(host: BurstHost, token: number, startPos: number, steps: number): Promise<Int32Array> {
  const c = host.cfg;
  const out = new Int32Array(steps);
  const posWords = new Uint32Array(MAX_BURST_STEPS * 4);
  const embedGroups = Math.ceil(c.dModel / 64);
  let curTok = token, curPos = startPos, done = 0;
  while (done < steps) {
    const k = Math.min(MAX_BURST_STEPS, steps - done);
    for (let s = 0; s < k; s++) posWords[s * 4] = Math.min(Math.max(curPos + s, 0), c.maxSeq - 1);
    const q = host.device.queue;
    host.setX(host.embed(curTok));
    q.writeBuffer(host.burstPosStaging, 0, posWords.buffer, 0, k * 16);
    const enc = host.device.createCommandEncoder();
    for (let s = 0; s < k; s++) {
      enc.copyBufferToBuffer(host.burstPosStaging, s * 16, host.dyn, 0, 16);
      enc.copyBufferToBuffer(host.burstArgStaging, s * 16, host.argDyn, 0, 16);
      if (s > 0) enc.copyBufferToBuffer(host.burstStepStaging, s * 16, host.burstStepDyn, 0, 16);
      const pass = enc.beginComputePass();
      if (s > 0) {
        pass.setPipeline(host.embStepPipe);
        pass.setBindGroup(0, host.burstEmbedBind);
        pass.dispatchWorkgroups(embedGroups, 1, 1);
      }
      for (let i = 0; i < host.ops.length; i++) {
        const op = host.ops[i];
        pass.setPipeline(op.pipeline);
        pass.setBindGroup(0, op.bind);
        pass.dispatchWorkgroups(...op.groups);
      }
      pass.end();
    }
    const readBytes = k * 4;
    enc.copyBufferToBuffer(host.b.argOut, 0, host.readback, 0, readBytes);
    q.submit([enc.finish()]);
    host.markArgDynDirty();
    await awaitGpu(host.device, host.readback.mapAsync(GPUMapMode.READ, 0, readBytes));
    const chunk = new Int32Array(host.readback.getMappedRange(0, readBytes).slice(0));
    host.readback.unmap();
    out.set(chunk, done);
    curTok = chunk[k - 1];
    curPos += k;
    done += k;
  }
  return out;
}
