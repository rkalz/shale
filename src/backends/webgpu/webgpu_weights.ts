// WebGPU weight/buffer upload helpers and cached compute pipeline compilation.
import {
  QUANT, ropeTables, type SilConfig, type SilLayer, type SilMatrix,
} from '../../core/web_silicon_format.js';
import {
  MAX_BURST_STEPS, MAX_RECENT_PENALTY, PREFILL_BATCH, USAGE_STORAGE, USAGE_UNIFORM, adaptSubgroups64,
  type LayerBufs, type MatBufs, type QkvBuf, type Word,
} from './webgpu_wgsl.js';

export interface GpuMem {
  device: GPUDevice;
  gpuBytes: number;
  maxBindingBytes: number;
  allocatedBuffers: GPUBuffer[];
  bufferSizes: Map<GPUBuffer, number>;
  trackTarget: GPUBuffer[] | null;
}

export function gpuAllocBuf(m: GpuMem, sizeBytes: number, usage: number = USAGE_STORAGE, label = ''): GPUBuffer {
  const size = Math.max(16, Math.ceil(sizeBytes / 4) * 4);
  m.gpuBytes += size;
  const b = m.device.createBuffer({ size, usage, label });
  m.allocatedBuffers.push(b);
  m.bufferSizes.set(b, size);
  if (m.trackTarget) m.trackTarget.push(b);
  return b;
}

export function gpuFreeBuf(m: GpuMem, b: GPUBuffer | undefined | null): void {
  if (!b) return;
  const sz = m.bufferSizes.get(b);
  if (sz !== undefined) {
    m.bufferSizes.delete(b);
    m.gpuBytes = Math.max(0, m.gpuBytes - sz);
  }
  try { b.destroy(); } catch { /* ignore */ }
}

export function gpuUpload(m: GpuMem, typed: ArrayBufferView, label = 'w'): GPUBuffer {
  const rem = typed.byteLength & 3;
  if (rem === 0) {
    const b = gpuAllocBuf(m, typed.byteLength, USAGE_STORAGE, label);
    m.device.queue.writeBuffer(b, 0, typed.buffer as ArrayBuffer, typed.byteOffset, typed.byteLength);
    return b;
  }
  const padded = new Uint8Array(Math.ceil(typed.byteLength / 4) * 4);
  padded.set(new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength));
  const b = gpuAllocBuf(m, padded.byteLength, USAGE_STORAGE, label);
  m.device.queue.writeBuffer(b, 0, padded.buffer, 0, padded.byteLength);
  return b;
}

export function gpuUniform(m: GpuMem, words: Word[]): GPUBuffer {
  const ab = new ArrayBuffer(Math.max(16, Math.ceil(words.length / 4) * 16));
  const dv = new DataView(ab);
  words.forEach((w, i) => {
    if (typeof w === 'object') dv.setFloat32(i * 4, w.f, true);
    else dv.setUint32(i * 4, w >>> 0, true);
  });
  const b = gpuAllocBuf(m, ab.byteLength, USAGE_UNIFORM, 'params');
  m.device.queue.writeBuffer(b, 0, ab);
  return b;
}

/** Upload a matrix, automatically row-chunking along multiples of 64 rows if it exceeds `maxStorageBufferBindingSize`. */
export function gpuUploadMat(mem: GpuMem, m: SilMatrix, allowChunk = true): MatBufs {
  const rowMainBytes = m.qt === QUANT.FP32 ? m.cols * 4 : (m.qt === QUANT.Q4_0 ? (m.pcols / 2) : (m.pcols / 5));
  const rowScElems = m.qt === QUANT.Q4_0 ? (m.pcols / 32) : 1;
  const totalMain = m.qt === QUANT.FP32 ? m.f32!.byteLength : m.qs!.byteLength;
  if (!allowChunk || totalMain <= mem.maxBindingBytes) {
    if (totalMain > mem.maxBindingBytes) {
      throw new Error(`webgpu: unsplit matrix (${(totalMain / 1048576).toFixed(1)} MiB) exceeds maxStorageBufferBindingSize (${(mem.maxBindingBytes / 1048576).toFixed(1)} MiB)`);
    }
    if (m.qt === QUANT.FP32) {
      return [{ rowOff: 0, rows: m.rows, cols: m.cols, pcols: m.pcols, qt: m.qt, w: gpuUpload(mem, m.f32!) }];
    }
    return [{
      rowOff: 0, rows: m.rows, cols: m.cols, pcols: m.pcols, qt: m.qt,
      qs: gpuUpload(mem, m.qs!),
      sc: gpuUpload(mem, new Uint8Array(m.sc!.buffer, m.sc!.byteOffset, m.sc!.byteLength)),
    }];
  }
  const maxRowsPerChunk = Math.max(64, Math.floor(mem.maxBindingBytes / Math.max(1, rowMainBytes) / 64) * 64);
  const chunks: MatBufs = [];
  for (let r0 = 0; r0 < m.rows; r0 += maxRowsPerChunk) {
    const nr = Math.min(maxRowsPerChunk, m.rows - r0);
    if (m.qt === QUANT.FP32) {
      const sub = m.f32!.subarray(r0 * m.cols, (r0 + nr) * m.cols);
      chunks.push({ rowOff: r0, rows: nr, cols: m.cols, pcols: m.pcols, qt: m.qt, w: gpuUpload(mem, sub) });
    } else {
      const qSub = m.qs!.subarray(r0 * rowMainBytes, (r0 + nr) * rowMainBytes);
      const sSub = m.sc!.subarray(r0 * rowScElems, (r0 + nr) * rowScElems);
      chunks.push({
        rowOff: r0, rows: nr, cols: m.cols, pcols: m.pcols, qt: m.qt,
        qs: gpuUpload(mem, qSub),
        sc: gpuUpload(mem, new Uint8Array(sSub.buffer, sSub.byteOffset, sSub.byteLength)),
      });
    }
  }
  return chunks;
}

/** Concatenate unpadded rows of `[wq, wk, wv]` into a single stacked `[qDim + 2*kvDim, dModel]` GPU matrix. */
export function gpuUploadStackedQkv(mem: GpuMem, wq: SilMatrix, wk: SilMatrix, wv: SilMatrix): QkvBuf {
  if (wq.qt === QUANT.FP32) {
    const qLen = wq.rows * wq.cols, kLen = wk.rows * wk.cols, vLen = wv.rows * wv.cols;
    const all = new Float32Array(qLen + kLen + vLen);
    all.set(wq.f32!.subarray(0, qLen), 0);
    all.set(wk.f32!.subarray(0, kLen), qLen);
    all.set(wv.f32!.subarray(0, vLen), qLen + kLen);
    return { qt: wq.qt, cols: wq.cols, pcols: wq.pcols, w: gpuUpload(mem, all, 'wqkv_f32') };
  }
  const rowQb = wq.qt === QUANT.Q4_0 ? (wq.pcols / 2) : (wq.pcols / 5);
  const rowSc = wq.qt === QUANT.Q4_0 ? (wq.pcols / 32) : 1;
  const qQb = wq.rows * rowQb, kQb = wk.rows * rowQb, vQb = wv.rows * rowQb;
  const qsAll = new Uint8Array(qQb + kQb + vQb);
  qsAll.set(wq.qs!.subarray(0, qQb), 0);
  qsAll.set(wk.qs!.subarray(0, kQb), qQb);
  qsAll.set(wv.qs!.subarray(0, vQb), qQb + kQb);

  const qSc = wq.rows * rowSc, kSc = wk.rows * rowSc, vSc = wv.rows * rowSc;
  const scAll = new Uint16Array(qSc + kSc + vSc);
  scAll.set(wq.sc!.subarray(0, qSc), 0);
  scAll.set(wk.sc!.subarray(0, kSc), qSc);
  scAll.set(wv.sc!.subarray(0, vSc), qSc + kSc);
  return { qt: wq.qt, cols: wq.cols, pcols: wq.pcols, qs: gpuUpload(mem, qsAll, 'wqkv_qs'), sc: gpuUpload(mem, scAll, 'wqkv_sc') };
}

export interface CoreScratchBufs {
  b: Record<string, GPUBuffer>;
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
  batchXHostScratch: Float32Array;
  readback: GPUBuffer;
  dyn: GPUBuffer;
  batchDyn: GPUBuffer;
  argDyn: GPUBuffer;
}

export function gpuAllocCoreScratch(
  mem: GpuMem,
  cfg: SilConfig,
  nLayers: number,
  withHead: boolean,
  useKvFp16: boolean,
  xStride: number,
  qStride: number,
  kvStride: number,
  ffStride: number,
  argDynScratch: Uint32Array<ArrayBuffer>,
): CoreScratchBufs {
  mem.trackTarget = null;
  const kvElemBytes = useKvFp16 ? 2 : 4;
  const b: Record<string, GPUBuffer> = {
    x: gpuAllocBuf(mem, xStride * 4, USAGE_STORAGE, 'x'),
    xn: gpuAllocBuf(mem, xStride * 4, USAGE_STORAGE, 'xn'),
    q: gpuAllocBuf(mem, qStride * 4),
    k: gpuAllocBuf(mem, kvStride * 4),
    v: gpuAllocBuf(mem, kvStride * 4),
    v0: gpuAllocBuf(mem, kvStride * 4),
    ao: gpuAllocBuf(mem, qStride * 4),
    h1: gpuAllocBuf(mem, ffStride * 4),
    kc: gpuAllocBuf(mem, Math.max(1, nLayers) * cfg.maxSeq * cfg.kvDim * kvElemBytes, USAGE_STORAGE, 'kcache'),
    vc: gpuAllocBuf(mem, Math.max(1, nLayers) * cfg.maxSeq * cfg.kvDim * kvElemBytes, USAGE_STORAGE, 'vcache'),
  };
  if (cfg.subln) {
    b.ao2 = gpuAllocBuf(mem, qStride * 4);
    b.h2 = gpuAllocBuf(mem, ffStride * 4);
  }
  const batchX = gpuAllocBuf(mem, PREFILL_BATCH * xStride * 4, USAGE_STORAGE, 'batch_x');
  const batchXn = gpuAllocBuf(mem, PREFILL_BATCH * xStride * 4, USAGE_STORAGE, 'batch_xn');
  const batchQ = gpuAllocBuf(mem, PREFILL_BATCH * qStride * 4, USAGE_STORAGE, 'batch_q');
  const batchK = gpuAllocBuf(mem, PREFILL_BATCH * kvStride * 4, USAGE_STORAGE, 'batch_k');
  const batchV = gpuAllocBuf(mem, PREFILL_BATCH * kvStride * 4, USAGE_STORAGE, 'batch_v');
  const batchV0 = gpuAllocBuf(mem, PREFILL_BATCH * kvStride * 4, USAGE_STORAGE, 'batch_v0');
  const batchAo = gpuAllocBuf(mem, PREFILL_BATCH * qStride * 4, USAGE_STORAGE, 'batch_ao');
  const batchH1 = gpuAllocBuf(mem, PREFILL_BATCH * ffStride * 4, USAGE_STORAGE, 'batch_h1');
  const batchAo2 = cfg.subln ? gpuAllocBuf(mem, PREFILL_BATCH * qStride * 4, USAGE_STORAGE, 'batch_ao2') : null;
  const batchH2 = cfg.subln ? gpuAllocBuf(mem, PREFILL_BATCH * ffStride * 4, USAGE_STORAGE, 'batch_h2') : null;
  const batchXHostScratch = new Float32Array(PREFILL_BATCH * xStride);

  const maxReadBytes = Math.max((cfg.dModel + cfg.kvDim) * 4, withHead ? 16 + cfg.vocab * 4 : 64, MAX_BURST_STEPS * 4);
  const rbSize = Math.max(64, Math.ceil(maxReadBytes / 4) * 4);
  const readback = mem.device.createBuffer({ size: rbSize, usage: 0x01 | 0x08, label: 'readback' });
  mem.allocatedBuffers.push(readback);
  mem.bufferSizes.set(readback, rbSize);
  const dyn = gpuAllocBuf(mem, 16, USAGE_UNIFORM, 'dyn');
  const batchDyn = gpuAllocBuf(mem, 16, USAGE_UNIFORM, 'batch_dyn');
  const argDyn = gpuAllocBuf(mem, 16, USAGE_UNIFORM, 'arg_dyn');
  mem.device.queue.writeBuffer(argDyn, 0, argDynScratch);

  const rt = ropeTables(cfg);
  b.rcos = gpuUpload(mem, rt.cos, 'rope_cos');
  b.rsin = gpuUpload(mem, rt.sin, 'rope_sin');
  return {
    b, batchX, batchXn, batchQ, batchK, batchV, batchV0, batchAo, batchAo2, batchH1, batchH2,
    batchXHostScratch, readback, dyn, batchDyn, argDyn,
  };
}

export function gpuUploadHeadBufs(
  mem: GpuMem,
  cfg: SilConfig,
  b: Record<string, GPUBuffer>,
  rmsFinal: Float32Array,
  head: SilMatrix,
  owned: GPUBuffer[],
): { rmsFinal: GPUBuffer; head: MatBufs } {
  mem.trackTarget = owned;
  b.logits = gpuAllocBuf(mem, cfg.vocab * 4, USAGE_STORAGE, 'logits');
  b.recent = gpuAllocBuf(mem, MAX_RECENT_PENALTY * 4, USAGE_STORAGE, 'recent_ids');
  b.argOut = gpuAllocBuf(mem, MAX_BURST_STEPS * 4, USAGE_STORAGE, 'arg_out');
  return { rmsFinal: gpuUpload(mem, rmsFinal), head: gpuUploadMat(mem, head, true) };
}

export function gpuUploadLayerBufs(mem: GpuMem, L: SilLayer, subln: number, owned: GPUBuffer[]): LayerBufs {
  mem.trackTarget = owned;
  const o: LayerBufs = {
    rmsAtt: gpuUpload(mem, L.rmsAtt),
    rmsFfn: gpuUpload(mem, L.rmsFfn),
    wqkv: gpuUploadStackedQkv(mem, L.wq, L.wk, L.wv),
    wo: gpuUploadMat(mem, L.wo),
    w1: gpuUploadMat(mem, L.w1, false)[0],
    w3: gpuUploadMat(mem, L.w3, false)[0],
    w2: gpuUploadMat(mem, L.w2),
  };
  if (subln) {
    o.rmsSubAtt = gpuUpload(mem, L.rmsSubAtt!);
    o.rmsSubFfn = gpuUpload(mem, L.rmsSubFfn!);
  }
  return o;
}

const pipelineCache = new WeakMap<GPUDevice, Map<string, Promise<{ P: Record<string, GPUComputePipeline>; useSubgroups: boolean }>>>();

async function compilePipelinesUncached(
  dev: GPUDevice,
  K: Record<string, string>,
  useKvFp16: boolean,
): Promise<{ P: Record<string, GPUComputePipeline>; useSubgroups: boolean }> {
  let canSubgroups = dev.features.has('subgroups' as GPUFeatureName);
  if (canSubgroups) {
    try {
      dev.pushErrorScope('validation');
      const mod1 = dev.createShaderModule({ code: adaptSubgroups64(K.GEMV_Q4), label: 'sg_probe_gemv4' });
      const mod2 = dev.createShaderModule({ code: adaptSubgroups64(K.GEMV_FFN_Q4), label: 'sg_probe_ffn4' });
      const mod3 = dev.createShaderModule({ code: adaptSubgroups64(K.GEMV_FFN_T158), label: 'sg_probe_ffnt4' });
      await Promise.all([
        dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod1, entryPoint: 'main' } }),
        dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod2, entryPoint: 'main' } }),
        dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod3, entryPoint: 'main' } }),
      ]);
      const err = await dev.popErrorScope();
      if (err) canSubgroups = false;
    } catch {
      try { await dev.popErrorScope(); } catch { /* ignore */ }
      canSubgroups = false;
    }
  }

  const mk = (rawCode: string, label: string, useSg = false): Promise<GPUComputePipeline> => {
    const code = useSg && canSubgroups ? adaptSubgroups64(rawCode) : rawCode;
    return dev.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: dev.createShaderModule({ code, label }), entryPoint: 'main' },
    });
  };

  const ropeName = useKvFp16 ? K.ROPE_QK_KV_F16 : K.ROPE_QK_KV;
  const attName = useKvFp16 ? K.ATTENTION_F16 : K.ATTENTION;
  const ropeBatchName = useKvFp16 ? K.ROPE_QK_KV_BATCH_F16 : K.ROPE_QK_KV_BATCH;
  const attBatchName = useKvFp16 ? K.ATTENTION_BATCH_F16 : K.ATTENTION_BATCH;

  const [
    gf, gq, gt, qkvf, qkvq, qkvt, ffnf, ffnq, ffnt, rms, ropeKv, att, arg, embStep,
    rmsb, gbf, gbq, gbt, qkvbf, qkvbq, qkvbt, ffnbf, ffnbq, ffnbt, ropeKvb, attb,
  ] = await Promise.all([
    mk(K.GEMV_FP32, 'gemv_fp32', true),
    mk(K.GEMV_Q4, 'gemv_q4', true),
    mk(K.GEMV_T158, 'gemv_t158', true),
    mk(K.GEMV_QKV_FP32, 'qkv_fp32', true),
    mk(K.GEMV_QKV_Q4, 'qkv_q4', true),
    mk(K.GEMV_QKV_T158, 'qkv_t158', true),
    mk(K.GEMV_FFN_FP32, 'ffn_fp32', true),
    mk(K.GEMV_FFN_Q4, 'ffn_q4', true),
    mk(K.GEMV_FFN_T158, 'ffn_t158', true),
    mk(K.RMSNORM, 'rmsnorm'),
    mk(ropeName, 'rope_qk_kv'),
    mk(attName, 'attention'),
    mk(K.ARGMAX, 'argmax'),
    mk(K.EMBED_STEP, 'embed_step'),
    mk(K.RMSNORM_BATCH, 'rmsnorm_batch'),
    mk(K.GEMM_BATCH_FP32, 'gemm_batch_fp32'),
    mk(K.GEMM_BATCH_Q4, 'gemm_batch_q4'),
    mk(K.GEMM_BATCH_T158, 'gemm_batch_t158'),
    mk(K.GEMM_QKV_BATCH_FP32, 'qkv_batch_fp32'),
    mk(K.GEMM_QKV_BATCH_Q4, 'qkv_batch_q4'),
    mk(K.GEMM_QKV_BATCH_T158, 'qkv_batch_t158'),
    mk(K.GEMM_FFN_BATCH_FP32, 'ffn_batch_fp32'),
    mk(K.GEMM_FFN_BATCH_Q4, 'ffn_batch_q4'),
    mk(K.GEMM_FFN_BATCH_T158, 'ffn_batch_t158'),
    mk(ropeBatchName, 'rope_qk_kv_batch'),
    mk(attBatchName, 'attention_batch'),
  ]);
  const P: Record<string, GPUComputePipeline> = {
    [QUANT.FP32]: gf, [QUANT.Q4_0]: gq, [QUANT.T158]: gt,
    [`qkv_${QUANT.FP32}`]: qkvf, [`qkv_${QUANT.Q4_0}`]: qkvq, [`qkv_${QUANT.T158}`]: qkvt,
    [`ffn_${QUANT.FP32}`]: ffnf, [`ffn_${QUANT.Q4_0}`]: ffnq, [`ffn_${QUANT.T158}`]: ffnt,
    rms, ropeKv, att, arg, embStep,
    rmsb,
    [`gb_${QUANT.FP32}`]: gbf, [`gb_${QUANT.Q4_0}`]: gbq, [`gb_${QUANT.T158}`]: gbt,
    [`qkvb_${QUANT.FP32}`]: qkvbf, [`qkvb_${QUANT.Q4_0}`]: qkvbq, [`qkvb_${QUANT.T158}`]: qkvbt,
    [`ffnb_${QUANT.FP32}`]: ffnbf, [`ffnb_${QUANT.Q4_0}`]: ffnbq, [`ffnb_${QUANT.T158}`]: ffnbt,
    ropeKvb, attb,
  };
  return { P, useSubgroups: canSubgroups };
}

export function getWebGpuPipelines(
  dev: GPUDevice,
  kernels: Record<string, string>,
  rawSource: string,
  useKvFp16: boolean,
): Promise<{ P: Record<string, GPUComputePipeline>; useSubgroups: boolean }> {
  const cacheKey = `${useKvFp16 ? 'f16' : 'f32'}:${rawSource.length}:${rawSource.slice(0, 64)}`;
  let devMap = pipelineCache.get(dev);
  if (!devMap) {
    devMap = new Map();
    pipelineCache.set(dev, devMap);
  }
  let cached = devMap.get(cacheKey);
  if (!cached) {
    cached = compilePipelinesUncached(dev, kernels, useKvFp16);
    devMap.set(cacheKey, cached);
  }
  return cached;
}
