// WebGPU engine (Wave 6):
// - 4-row/workgroup vectorized decode GEMV (`vec4<f32>` row accumulators + branchless `vec4<f32>` activation reuse)
// - Single-pass fused `SwiGLU` (`W1 + W3` sharing one `x` read) & 2-phase `ReLU^2` `W3` zero-skipping
// - Zero-scratch Online FlashDecoding `ATTENTION` (`hd <= 256`, 8-way sequence-parallel coalesced subtiles)
// - Universal WGSL 1.0 `KV-FP16` (`kvFp16: 'auto' | boolean`, 50% lower KV VRAM & bandwidth)
// - True `B <= 16` batched prefill GEMM (`16x` less weight traffic & `16x` fewer prefill dispatches)
// - Layer-by-layer `SilByteSource` streaming (`>2 GiB` 1.7B–3.2B+ models without a single giant ArrayBuffer),
//   compact `FP16` `TokenEmbedTable` (`-50%` host embedding RAM), and automatic `maxStorageBufferBindingSize` row-chunking.
import {
  parseSil, parseSilHeadSlice, parseSilLayerSlice, readSilConfig, ropeTables, silLayout,
  fp32ToFp16Bits, isSilByteSource, TokenEmbedTable,
  FLAG, QUANT,
  type SilByteSource, type SilConfig, type SilInput, type SilLayer, type SilMatrix, type SilModel,
} from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type ProfileResult } from '../web_backend.js';
import { awaitGpu } from './webgpu_device.js';

const USAGE_STORAGE = 0x80 | 0x08 | 0x04; // STORAGE | COPY_DST | COPY_SRC
const USAGE_UNIFORM = 0x40 | 0x08;        // UNIFORM | COPY_DST
const MAX_RECENT_PENALTY = 64;
const MAX_BURST_STEPS = 32;
const MAX_GPU_EMB_BYTES = 32 * 1024 * 1024;
const PREFILL_BATCH = 16;
const AUTO_KV_FP16_BYTES = 128 * 1024 * 1024;

/** Pad activation dimensions to a multiple of 160 floats (`lcm(32, 80)`), guaranteeing 16-byte `vec4<f32>` alignment and zeroed `[cols, pcols)` tails. */
const padDim = (d: number): number => Math.max(160, Math.ceil(d / 160) * 160);

type Word = number | { f: number };
interface MatChunk { rowOff: number; rows: number; cols: number; pcols: number; qt: number; w?: GPUBuffer; qs?: GPUBuffer; sc?: GPUBuffer }
type MatBufs = MatChunk[];
interface QkvBuf { qt: number; cols: number; pcols: number; w?: GPUBuffer; qs?: GPUBuffer; sc?: GPUBuffer }
interface LayerBufs {
  rmsAtt: GPUBuffer; rmsFfn: GPUBuffer; rmsSubAtt?: GPUBuffer; rmsSubFfn?: GPUBuffer;
  wqkv: QkvBuf; wo: MatBufs; w1: MatChunk; w3: MatChunk; w2: MatBufs;
}
interface Op { pipeline: GPUComputePipeline; bind: GPUBindGroup; groups: [number, number, number]; kind: string; layer: number }
interface ReadSpec { src: GPUBuffer; srcOffset?: number; dstOffset: number; bytes: number }

export interface WebGpuOptions {
  /** number of layers to run on GPU (default: all) */
  nLayers?: number;
  /** whether the GPU also runs final norm + lm_head (default: true iff all layers are on GPU) */
  head?: boolean;
  /** contents of kernels/webgpu_infer.wgsl */
  kernels?: string;
  /** optional pre-extracted `TokenEmbedTable` or `Float32Array` shared with HybridEngine */
  tokEmb?: Float32Array | TokenEmbedTable;
  /** detach `token_emb` from backing `.sil` buffer (compressing >64 MiB tables to FP16) */
  detachHostBuffer?: boolean;
  /** KV cache precision: `true` = FP16 (`pack2x16float`), `false` = FP32, `'auto'` = FP16 when total FP32 KV >= 128 MiB */
  kvFp16?: boolean | 'auto';
  /** optional override for max single storage buffer binding bytes (for testing row-chunked split bindings) */
  maxBindingBytes?: number;
}

const TREE_RED4_64 = `  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let sum4 = red4[0];`;

const SUBGROUP_RED4_64 = `  let _sgs = subgroupAdd(acc);
  if (sg_lane == 0u) { red4[lane / sg_size] = _sgs; }
  workgroupBarrier();
  var sum4 = vec4<f32>(0.0);
  if (lane == 0u) {
    let _nsg = (64u + sg_size - 1u) / sg_size;
    for (var _k = 0u; _k < _nsg; _k = _k + 1u) { sum4 = sum4 + red4[_k]; }
  }`;

const TREE_DUAL4_64 = `    red4[lane] = acc_g;
    red4_b[lane] = acc_u;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s = s >> 1u) {
      if (lane < s) {
        red4[lane] = red4[lane] + red4[lane + s];
        red4_b[lane] = red4_b[lane] + red4_b[lane + s];
      }
      workgroupBarrier();
    }`;

const SUBGROUP_DUAL4_64 = `    let _sgg = subgroupAdd(acc_g);
    let _sgu = subgroupAdd(acc_u);
    if (sg_lane == 0u) {
      let _sgi = lane / sg_size;
      red4[_sgi] = _sgg;
      red4_b[_sgi] = _sgu;
    }
    workgroupBarrier();
    if (lane == 0u) {
      var _sumg = vec4<f32>(0.0);
      var _sumu = vec4<f32>(0.0);
      let _nsg2 = (64u + sg_size - 1u) / sg_size;
      for (var _k2 = 0u; _k2 < _nsg2; _k2 = _k2 + 1u) {
        _sumg = _sumg + red4[_k2];
        _sumu = _sumu + red4_b[_k2];
      }
      red4[0] = _sumg;
      red4_b[0] = _sumu;
    }`;

const TREE_GATE4_64 = `  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let gate4 = red4[0];`;

const SUBGROUP_GATE4_64 = `  let _sgs1 = subgroupAdd(acc);
  if (sg_lane == 0u) { red4[lane / sg_size] = _sgs1; }
  workgroupBarrier();
  if (lane == 0u) {
    var _sum1 = vec4<f32>(0.0);
    let _nsg1 = (64u + sg_size - 1u) / sg_size;
    for (var _k1 = 0u; _k1 < _nsg1; _k1 = _k1 + 1u) { _sum1 = _sum1 + red4[_k1]; }
    red4[0] = _sum1;
  }
  workgroupBarrier();
  let gate4 = red4[0];`;

const TREE_GATE4_T158_64 = `  red4[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red4[lane] = red4[lane] + red4[lane + s]; }
    workgroupBarrier();
  }
  let gate4 = red4[0] * s1;`;

const SUBGROUP_GATE4_T158_64 = `  let _sgs1 = subgroupAdd(acc);
  if (sg_lane == 0u) { red4[lane / sg_size] = _sgs1; }
  workgroupBarrier();
  if (lane == 0u) {
    var _sum1 = vec4<f32>(0.0);
    let _nsg1 = (64u + sg_size - 1u) / sg_size;
    for (var _k1 = 0u; _k1 < _nsg1; _k1 = _k1 + 1u) { _sum1 = _sum1 + red4[_k1]; }
    red4[0] = _sum1;
  }
  workgroupBarrier();
  let gate4 = red4[0] * s1;`;

function adaptSubgroups64(code: string): string {
  const sig = 'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {';
  if (!code.includes(sig) || !code.includes(TREE_RED4_64)) return code;
  let out = 'enable subgroups;\n' + code.replace(
    sig,
    'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sg_lane: u32, @builtin(subgroup_size) sg_size: u32) {',
  );
  if (out.includes(TREE_DUAL4_64)) out = out.replace(TREE_DUAL4_64, SUBGROUP_DUAL4_64);
  if (out.includes(TREE_GATE4_T158_64)) out = out.replace(TREE_GATE4_T158_64, SUBGROUP_GATE4_T158_64);
  else if (out.includes(TREE_GATE4_64)) out = out.replace(TREE_GATE4_64, SUBGROUP_GATE4_64);
  out = out.replace(TREE_RED4_64, SUBGROUP_RED4_64);
  return out;
}

// Fast local FP16 -> FP32 table for KV-FP16 migration readback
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

export class WebGpuEngine implements Engine {
  name = 'webgpu';
  gpuBytes = 0;
  device!: GPUDevice;
  cfg!: SilConfig;
  embTable!: TokenEmbedTable;
  nLayers = 0;
  withHead = false;
  layerOps = 0;
  headLogitsOps = 0;
  useSubgroups = false;
  useKvFp16 = false;
  private maxBindingBytes = 134217728;
  private b!: Record<string, GPUBuffer>;
  private W!: { layers: LayerBufs[]; rmsFinal?: GPUBuffer; head?: MatBufs };
  private P!: Record<string, GPUComputePipeline>;
  private kernels: Record<string, string> = {};
  private ops: Op[] = [];
  private batchOps: Op[] = [];
  private batchLayerStart: number[] = [];
  private curLayer = -1;
  /** op index where each layer starts (+ one past the last layer); the lm_head + argmax ops follow */
  private layerStart: number[] = [];
  private allocatedBuffers: GPUBuffer[] = [];
  private bufferSizes = new Map<GPUBuffer, number>();
  private layerOwnedBuffers: GPUBuffer[][] = [];
  private headOwnedBuffers: GPUBuffer[] = [];
  private trackTarget: GPUBuffer[] | null = null;
  private dyn!: GPUBuffer;
  private dynScratch = new Uint32Array(4);
  private batchDyn!: GPUBuffer;
  private batchDynScratch = new Uint32Array(4);
  private argDyn!: GPUBuffer;
  private argDynScratch = new Uint32Array(4);
  private argDynDirty = false;
  private readback!: GPUBuffer;

  // True batched prefill (`B <= 16`) GPU activation buffers & host staging
  private xStride = 160;
  private qStride = 160;
  private kvStride = 160;
  private ffStride = 160;
  private batchX!: GPUBuffer;
  private batchXn!: GPUBuffer;
  private batchQ!: GPUBuffer;
  private batchK!: GPUBuffer;
  private batchV!: GPUBuffer;
  private batchV0!: GPUBuffer;
  private batchAo!: GPUBuffer;
  private batchAo2: GPUBuffer | null = null;
  private batchH1!: GPUBuffer;
  private batchH2: GPUBuffer | null = null;
  private batchXHostScratch!: Float32Array;
  private pipeOut: [GPUBuffer | null, GPUBuffer | null] = [null, null];
  private pipeCap = 0;

  // Lazy multi-token GPU burst resources (`embTable <= 32 MiB`)
  private burstEmb: GPUBuffer | null = null;
  private burstStepDyn: GPUBuffer | null = null;
  private burstPosStaging: GPUBuffer | null = null;
  private burstArgStaging: GPUBuffer | null = null;
  private burstStepStaging: GPUBuffer | null = null;
  private burstEmbedBind: GPUBindGroup | null = null;

  /** Backward-compatible byte-length view of host embedding storage. */
  get tokEmbBytes(): number {
    return this.embTable.byteLength;
  }

  static async create(device: GPUDevice, sil: SilInput | SilModel, opts: WebGpuOptions = {}): Promise<WebGpuEngine> {
    const self = new WebGpuEngine();
    self.device = device;
    if (!opts.kernels) throw new Error('webgpu: kernel source missing (pass the contents of kernels/webgpu_infer.wgsl)');
    self.kernels = parseKernels(opts.kernels);
    const devMaxBind = device.limits?.maxStorageBufferBindingSize ?? 134217728;
    self.maxBindingBytes = Math.max(2048, Math.floor((opts.maxBindingBytes ?? devMaxBind) / 256) * 256);

    const isStreamSource = isSilByteSource(sil);
    const parsedModel: SilModel | null = isStreamSource ? null : ('cfg' in sil ? sil : parseSil(sil));
    const cfg = self.cfg = parsedModel ? parsedModel.cfg : await readSilConfig(sil as SilByteSource);
    if (cfg.headDim > 256) {
      throw new Error(`webgpu: head_dim=${cfg.headDim} exceeds WGSL FlashDecoding shared-memory cap (256)`);
    }

    self.nLayers = opts.nLayers ?? cfg.nLayers;
    self.withHead = opts.head ?? (self.nLayers === cfg.nLayers);
    self.xStride = padDim(cfg.dModel);
    self.qStride = padDim(cfg.qDim);
    self.kvStride = padDim(cfg.kvDim);
    self.ffStride = padDim(cfg.dFf);

    const fp32KvSingle = Math.max(1, self.nLayers) * cfg.maxSeq * cfg.kvDim * 4;
    if (opts.kvFp16 === true) {
      self.useKvFp16 = (cfg.headDim & 1) === 0;
    } else if (opts.kvFp16 === false) {
      self.useKvFp16 = false;
    } else {
      self.useKvFp16 = (cfg.headDim & 1) === 0 && (2 * fp32KvSingle >= AUTO_KV_FP16_BYTES || fp32KvSingle > self.maxBindingBytes);
    }
    const kvCacheBytesEach = self.useKvFp16 ? Math.ceil(fp32KvSingle / 2) : fp32KvSingle;
    if (kvCacheBytesEach > self.maxBindingBytes) {
      throw new Error(`webgpu: KV cache (${(kvCacheBytesEach / 1048576).toFixed(1)} MiB) exceeds maxStorageBufferBindingSize (${(self.maxBindingBytes / 1048576).toFixed(1)} MiB)`);
    }

    if (opts.tokEmb instanceof TokenEmbedTable) {
      self.embTable = opts.tokEmb;
    } else if (opts.tokEmb instanceof Float32Array) {
      self.embTable = new TokenEmbedTable(cfg.vocab, cfg.dModel, opts.tokEmb);
    } else if (parsedModel) {
      self.embTable = new TokenEmbedTable(cfg.vocab, cfg.dModel, parsedModel.tokEmb);
    } else {
      self.embTable = await TokenEmbedTable.fromSource(sil as SilByteSource, cfg);
    }

    const pipePromise = self.buildPipelines(opts.kernels);
    if (parsedModel) {
      await self.buildBuffersFromModel(parsedModel);
    } else {
      await self.buildBuffersFromSource(sil as SilByteSource);
    }
    await pipePromise;
    self.buildPlan();
    if (opts.detachHostBuffer) self.detachHostBuffer();
    if (self.useKvFp16) self.name = 'webgpu(kv-fp16)';
    return self;
  }

  private buf(sizeBytes: number, usage: number = USAGE_STORAGE, label = ''): GPUBuffer {
    const size = Math.max(16, Math.ceil(sizeBytes / 4) * 4);
    this.gpuBytes += size;
    const b = this.device.createBuffer({ size, usage, label });
    this.allocatedBuffers.push(b);
    this.bufferSizes.set(b, size);
    if (this.trackTarget) this.trackTarget.push(b);
    return b;
  }
  private freeBuffer(b: GPUBuffer | undefined | null): void {
    if (!b) return;
    const sz = this.bufferSizes.get(b);
    if (sz !== undefined) {
      this.bufferSizes.delete(b);
      this.gpuBytes = Math.max(0, this.gpuBytes - sz);
    }
    try { b.destroy(); } catch { /* ignore */ }
  }
  private upload(typed: ArrayBufferView, label = 'w'): GPUBuffer {
    const rem = typed.byteLength & 3;
    if (rem === 0) {
      const b = this.buf(typed.byteLength, USAGE_STORAGE, label);
      this.device.queue.writeBuffer(b, 0, typed.buffer as ArrayBuffer, typed.byteOffset, typed.byteLength);
      return b;
    }
    const padded = new Uint8Array(Math.ceil(typed.byteLength / 4) * 4);
    padded.set(new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength));
    const b = this.buf(padded.byteLength, USAGE_STORAGE, label);
    this.device.queue.writeBuffer(b, 0, padded.buffer, 0, padded.byteLength);
    return b;
  }
  private uniform(words: Word[]): GPUBuffer {
    const ab = new ArrayBuffer(Math.max(16, Math.ceil(words.length / 4) * 16));
    const dv = new DataView(ab);
    words.forEach((w, i) => { if (typeof w === 'object') dv.setFloat32(i * 4, w.f, true); else dv.setUint32(i * 4, w >>> 0, true); });
    const b = this.buf(ab.byteLength, USAGE_UNIFORM, 'params');
    this.device.queue.writeBuffer(b, 0, ab);
    return b;
  }

  /** Upload a matrix, automatically row-chunking along multiples of 64 rows if it exceeds `maxStorageBufferBindingSize`. */
  private uploadMat(m: SilMatrix, allowChunk = true): MatBufs {
    const rowMainBytes = m.qt === QUANT.FP32 ? m.cols * 4 : (m.qt === QUANT.Q4_0 ? (m.pcols / 2) : (m.pcols / 5));
    const rowScElems = m.qt === QUANT.Q4_0 ? (m.pcols / 32) : 1;
    const totalMain = m.qt === QUANT.FP32 ? m.f32!.byteLength : m.qs!.byteLength;
    if (!allowChunk || totalMain <= this.maxBindingBytes) {
      if (totalMain > this.maxBindingBytes) {
        throw new Error(`webgpu: unsplit matrix (${(totalMain / 1048576).toFixed(1)} MiB) exceeds maxStorageBufferBindingSize (${(this.maxBindingBytes / 1048576).toFixed(1)} MiB)`);
      }
      if (m.qt === QUANT.FP32) {
        return [{ rowOff: 0, rows: m.rows, cols: m.cols, pcols: m.pcols, qt: m.qt, w: this.upload(m.f32!) }];
      }
      return [{
        rowOff: 0, rows: m.rows, cols: m.cols, pcols: m.pcols, qt: m.qt,
        qs: this.upload(m.qs!),
        sc: this.upload(new Uint8Array(m.sc!.buffer, m.sc!.byteOffset, m.sc!.byteLength)),
      }];
    }
    const maxRowsPerChunk = Math.max(64, Math.floor(this.maxBindingBytes / Math.max(1, rowMainBytes) / 64) * 64);
    const chunks: MatBufs = [];
    for (let r0 = 0; r0 < m.rows; r0 += maxRowsPerChunk) {
      const nr = Math.min(maxRowsPerChunk, m.rows - r0);
      if (m.qt === QUANT.FP32) {
        const sub = m.f32!.subarray(r0 * m.cols, (r0 + nr) * m.cols);
        chunks.push({ rowOff: r0, rows: nr, cols: m.cols, pcols: m.pcols, qt: m.qt, w: this.upload(sub) });
      } else {
        const qSub = m.qs!.subarray(r0 * rowMainBytes, (r0 + nr) * rowMainBytes);
        const sSub = m.sc!.subarray(r0 * rowScElems, (r0 + nr) * rowScElems);
        chunks.push({
          rowOff: r0, rows: nr, cols: m.cols, pcols: m.pcols, qt: m.qt,
          qs: this.upload(qSub),
          sc: this.upload(new Uint8Array(sSub.buffer, sSub.byteOffset, sSub.byteLength)),
        });
      }
    }
    return chunks;
  }

  /** Concatenate unpadded rows of `[wq, wk, wv]` into a single stacked `[qDim + 2*kvDim, dModel]` GPU matrix. */
  private uploadStackedQkv(wq: SilMatrix, wk: SilMatrix, wv: SilMatrix): QkvBuf {
    if (wq.qt === QUANT.FP32) {
      const qLen = wq.rows * wq.cols, kLen = wk.rows * wk.cols, vLen = wv.rows * wv.cols;
      const all = new Float32Array(qLen + kLen + vLen);
      all.set(wq.f32!.subarray(0, qLen), 0);
      all.set(wk.f32!.subarray(0, kLen), qLen);
      all.set(wv.f32!.subarray(0, vLen), qLen + kLen);
      return { qt: wq.qt, cols: wq.cols, pcols: wq.pcols, w: this.upload(all, 'wqkv_f32') };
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
    return { qt: wq.qt, cols: wq.cols, pcols: wq.pcols, qs: this.upload(qsAll, 'wqkv_qs'), sc: this.upload(scAll, 'wqkv_sc') };
  }

  private allocCoreScratchBuffers(): void {
    const { cfg } = this;
    const nL = this.nLayers;
    this.trackTarget = null;
    const kvElemBytes = this.useKvFp16 ? 2 : 4;
    const b: Record<string, GPUBuffer> = {
      x: this.buf(this.xStride * 4, USAGE_STORAGE, 'x'),
      xn: this.buf(this.xStride * 4, USAGE_STORAGE, 'xn'),
      q: this.buf(this.qStride * 4),
      k: this.buf(this.kvStride * 4),
      v: this.buf(this.kvStride * 4),
      v0: this.buf(this.kvStride * 4),
      ao: this.buf(this.qStride * 4),
      h1: this.buf(this.ffStride * 4),
      kc: this.buf(Math.max(1, nL) * cfg.maxSeq * cfg.kvDim * kvElemBytes, USAGE_STORAGE, 'kcache'),
      vc: this.buf(Math.max(1, nL) * cfg.maxSeq * cfg.kvDim * kvElemBytes, USAGE_STORAGE, 'vcache'),
    };
    if (cfg.subln) {
      b.ao2 = this.buf(this.qStride * 4);
      b.h2 = this.buf(this.ffStride * 4);
    }
    this.b = b;

    // Batched prefill (`B <= 16`) activation buffers
    this.batchX = this.buf(PREFILL_BATCH * this.xStride * 4, USAGE_STORAGE, 'batch_x');
    this.batchXn = this.buf(PREFILL_BATCH * this.xStride * 4, USAGE_STORAGE, 'batch_xn');
    this.batchQ = this.buf(PREFILL_BATCH * this.qStride * 4, USAGE_STORAGE, 'batch_q');
    this.batchK = this.buf(PREFILL_BATCH * this.kvStride * 4, USAGE_STORAGE, 'batch_k');
    this.batchV = this.buf(PREFILL_BATCH * this.kvStride * 4, USAGE_STORAGE, 'batch_v');
    this.batchV0 = this.buf(PREFILL_BATCH * this.kvStride * 4, USAGE_STORAGE, 'batch_v0');
    this.batchAo = this.buf(PREFILL_BATCH * this.qStride * 4, USAGE_STORAGE, 'batch_ao');
    this.batchH1 = this.buf(PREFILL_BATCH * this.ffStride * 4, USAGE_STORAGE, 'batch_h1');
    if (cfg.subln) {
      this.batchAo2 = this.buf(PREFILL_BATCH * this.qStride * 4, USAGE_STORAGE, 'batch_ao2');
      this.batchH2 = this.buf(PREFILL_BATCH * this.ffStride * 4, USAGE_STORAGE, 'batch_h2');
    }
    this.batchXHostScratch = new Float32Array(PREFILL_BATCH * this.xStride);

    const maxReadBytes = Math.max((cfg.dModel + cfg.kvDim) * 4, this.withHead ? 16 + cfg.vocab * 4 : 64, MAX_BURST_STEPS * 4);
    const rbSize = Math.max(64, Math.ceil(maxReadBytes / 4) * 4);
    this.readback = this.device.createBuffer({ size: rbSize, usage: 0x01 | 0x08, label: 'readback' });
    this.allocatedBuffers.push(this.readback);
    this.bufferSizes.set(this.readback, rbSize);
    this.dyn = this.buf(16, USAGE_UNIFORM, 'dyn');
    this.batchDyn = this.buf(16, USAGE_UNIFORM, 'batch_dyn');
    this.argDyn = this.buf(16, USAGE_UNIFORM, 'arg_dyn');
    this.device.queue.writeBuffer(this.argDyn, 0, this.argDynScratch);

    const rt = ropeTables(cfg);
    b.rcos = this.upload(rt.cos, 'rope_cos');
    b.rsin = this.upload(rt.sin, 'rope_sin');

    this.W = { layers: [] };
    this.layerOwnedBuffers = [];
    this.headOwnedBuffers = [];
  }

  private uploadLayerStruct(L: SilLayer): void {
    const owned: GPUBuffer[] = [];
    this.layerOwnedBuffers.push(owned);
    this.trackTarget = owned;
    const o: LayerBufs = {
      rmsAtt: this.upload(L.rmsAtt),
      rmsFfn: this.upload(L.rmsFfn),
      wqkv: this.uploadStackedQkv(L.wq, L.wk, L.wv),
      wo: this.uploadMat(L.wo),
      w1: this.uploadMat(L.w1, false)[0],
      w3: this.uploadMat(L.w3, false)[0],
      w2: this.uploadMat(L.w2),
    };
    if (this.cfg.subln) {
      o.rmsSubAtt = this.upload(L.rmsSubAtt!);
      o.rmsSubFfn = this.upload(L.rmsSubFfn!);
    }
    this.W.layers.push(o);
  }

  private uploadHeadStruct(rmsFinal: Float32Array, head: SilMatrix): void {
    this.trackTarget = this.headOwnedBuffers;
    this.b.logits = this.buf(this.cfg.vocab * 4, USAGE_STORAGE, 'logits');
    this.b.recent = this.buf(MAX_RECENT_PENALTY * 4, USAGE_STORAGE, 'recent_ids');
    this.b.argOut = this.buf(MAX_BURST_STEPS * 4, USAGE_STORAGE, 'arg_out');
    this.W.rmsFinal = this.upload(rmsFinal);
    this.W.head = this.uploadMat(head, true);
  }

  private async buildBuffersFromModel(model: SilModel): Promise<void> {
    this.allocCoreScratchBuffers();
    const inBrowserMain = typeof document !== 'undefined';
    for (let l = 0; l < this.nLayers; l++) {
      this.uploadLayerStruct(model.layers[l]);
      if (inBrowserMain && this.nLayers > 6 && (l & 3) === 3) await new Promise((r) => setTimeout(r, 0));
    }
    if (this.withHead) {
      this.uploadHeadStruct(model.rmsFinal, model.head);
    }
    this.trackTarget = null;
  }

  /** Stream layers one-by-one from a `SilByteSource` (~35–58 MiB peak JS slice, enabling >2 GiB 1.7B–3.2B+ models). */
  private async buildBuffersFromSource(src: SilByteSource): Promise<void> {
    this.allocCoreScratchBuffers();
    const layout = silLayout(this.cfg);
    const inBrowserMain = typeof document !== 'undefined';
    for (let l = 0; l < this.nLayers; l++) {
      const layerAb = await src.sliceBytes(layout.layersOffset + l * layout.layerBytes, layout.layerBytes);
      const parsedLayer = parseSilLayerSlice(layerAb, this.cfg);
      this.uploadLayerStruct(parsedLayer);
      if (inBrowserMain && (l & 1) === 1) await new Promise((r) => setTimeout(r, 0));
    }
    if (this.withHead) {
      const headAb = await src.sliceBytes(layout.headOffset, layout.headBytes);
      const parsedHead = parseSilHeadSlice(headAb, this.cfg);
      this.uploadHeadStruct(parsedHead.rmsFinal, parsedHead.head);
    }
    this.trackTarget = null;
  }

  private static pipelineCache = new WeakMap<GPUDevice, Map<string, Promise<{ P: Record<string, GPUComputePipeline>; useSubgroups: boolean }>>>();

  private async buildPipelines(rawSource: string): Promise<void> {
    const dev = this.device;
    const cacheKey = `${this.useKvFp16 ? 'f16' : 'f32'}:${rawSource.length}:${rawSource.slice(0, 64)}`;
    let devMap = WebGpuEngine.pipelineCache.get(dev);
    if (!devMap) {
      devMap = new Map();
      WebGpuEngine.pipelineCache.set(dev, devMap);
    }
    let cached = devMap.get(cacheKey);
    if (!cached) {
      cached = this.compilePipelinesUncached();
      devMap.set(cacheKey, cached);
    }
    const res = await cached;
    this.P = res.P;
    this.useSubgroups = res.useSubgroups;
  }

  private async compilePipelinesUncached(): Promise<{ P: Record<string, GPUComputePipeline>; useSubgroups: boolean }> {
    const dev = this.device;
    const K = this.kernels;

    // Probe whether `enable subgroups;` compiles cleanly on our 4-row `vec4<f32>` GEMV & SwiGLU/ReLU^2 FFN shaders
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
    this.useSubgroups = canSubgroups;

    const mk = (rawCode: string, label: string, useSg = false): Promise<GPUComputePipeline> => {
      const code = useSg && canSubgroups ? adaptSubgroups64(rawCode) : rawCode;
      return dev.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: dev.createShaderModule({ code, label }), entryPoint: 'main' },
      });
    };

    const ropeName = this.useKvFp16 ? K.ROPE_QK_KV_F16 : K.ROPE_QK_KV;
    const attName = this.useKvFp16 ? K.ATTENTION_F16 : K.ATTENTION;
    const ropeBatchName = this.useKvFp16 ? K.ROPE_QK_KV_BATCH_F16 : K.ROPE_QK_KV_BATCH;
    const attBatchName = this.useKvFp16 ? K.ATTENTION_BATCH_F16 : K.ATTENTION_BATCH;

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

  private opTo(list: Op[], kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void {
    const bind = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    list.push({ pipeline, bind, groups, kind, layer: this.curLayer });
  }
  private op(kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void {
    this.opTo(this.ops, kind, pipeline, entries, groups);
  }
  private bop(kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void {
    this.opTo(this.batchOps, kind, pipeline, entries, groups);
  }

  private static groups4Row(rows: number): [number, number, number] {
    const wg = Math.ceil(rows / 4);
    return [Math.min(wg, 65535), Math.ceil(wg / 65535), 1];
  }
  private static groups1Row(rows: number): [number, number, number] {
    return [Math.min(rows, 65535), Math.ceil(rows / 65535), 1];
  }

  private gemv(kind: string, chunks: MatBufs, xBuf: GPUBuffer, yBuf: GPUBuffer, accum = false): void {
    for (const c of chunks) {
      const u = this.uniform([c.rows, c.cols, c.pcols, accum ? 1 : 0, c.rowOff, 0, 0, 0]);
      const entries = c.qt === QUANT.FP32 ? [u, xBuf, c.w!, yBuf] : [u, xBuf, c.qs!, c.sc!, yBuf];
      this.op(kind, this.P[c.qt], entries, WebGpuEngine.groups4Row(c.rows));
    }
  }
  private gemvQkv(wb: QkvBuf, xBuf: GPUBuffer, qBuf: GPUBuffer, kBuf: GPUBuffer, vBuf: GPUBuffer): void {
    const { cfg } = this;
    const totRows = cfg.qDim + 2 * cfg.kvDim;
    const u = this.uniform([cfg.qDim, cfg.kvDim, wb.cols, wb.pcols]);
    const entries = wb.qt === QUANT.FP32
      ? [u, xBuf, wb.w!, qBuf, kBuf, vBuf]
      : [u, xBuf, wb.qs!, wb.sc!, qBuf, kBuf, vBuf];
    this.op('Wqkv', this.P[`qkv_${wb.qt}`], entries, WebGpuEngine.groups4Row(totRows));
  }
  private gemvFfnGlu(wb1: MatChunk, wb3: MatChunk, xBuf: GPUBuffer, yBuf: GPUBuffer, siluMode: number): void {
    const u = this.uniform([wb1.rows, wb1.cols, wb1.pcols, siluMode]);
    const entries = wb1.qt === QUANT.FP32
      ? [u, xBuf, wb1.w!, wb3.w!, yBuf]
      : [u, xBuf, wb1.qs!, wb1.sc!, wb3.qs!, wb3.sc!, yBuf];
    this.op('FFN', this.P[`ffn_${wb1.qt}`], entries, WebGpuEngine.groups4Row(wb1.rows));
  }
  private rms(xBuf: GPUBuffer, wBuf: GPUBuffer, oBuf: GPUBuffer, n: number): void {
    this.op('RMS', this.P.rms, [this.uniform([n, { f: this.cfg.rmsEps }, 0, 0]), xBuf, wBuf, oBuf], [1, 1, 1]);
  }

  private gemmBatch(kind: string, chunks: MatBufs, xBuf: GPUBuffer, xSt: number, yBuf: GPUBuffer, ySt: number, accum = false): void {
    for (const c of chunks) {
      const u = this.uniform([c.rows, c.cols, c.pcols, accum ? 1 : 0, c.rowOff, xSt, ySt, 0]);
      const entries = c.qt === QUANT.FP32 ? [u, this.batchDyn, xBuf, c.w!, yBuf] : [u, this.batchDyn, xBuf, c.qs!, c.sc!, yBuf];
      this.bop(kind, this.P[`gb_${c.qt}`], entries, WebGpuEngine.groups1Row(c.rows));
    }
  }
  private gemmQkvBatch(wb: QkvBuf, xBuf: GPUBuffer, qBuf: GPUBuffer, kBuf: GPUBuffer, vBuf: GPUBuffer): void {
    const { cfg } = this;
    const totRows = cfg.qDim + 2 * cfg.kvDim;
    const u = this.uniform([cfg.qDim, cfg.kvDim, wb.cols, wb.pcols, this.xStride, this.qStride, this.kvStride, 0]);
    const entries = wb.qt === QUANT.FP32
      ? [u, this.batchDyn, xBuf, wb.w!, qBuf, kBuf, vBuf]
      : [u, this.batchDyn, xBuf, wb.qs!, wb.sc!, qBuf, kBuf, vBuf];
    this.bop('Wqkv', this.P[`qkvb_${wb.qt}`], entries, WebGpuEngine.groups1Row(totRows));
  }
  private gemmFfnBatch(wb1: MatChunk, wb3: MatChunk, xBuf: GPUBuffer, yBuf: GPUBuffer, siluMode: number): void {
    const u = this.uniform([wb1.rows, wb1.cols, wb1.pcols, siluMode, this.xStride, this.ffStride, 0, 0]);
    const entries = wb1.qt === QUANT.FP32
      ? [u, this.batchDyn, xBuf, wb1.w!, wb3.w!, yBuf]
      : [u, this.batchDyn, xBuf, wb1.qs!, wb1.sc!, wb3.qs!, wb3.sc!, yBuf];
    this.bop('FFN', this.P[`ffnb_${wb1.qt}`], entries, WebGpuEngine.groups1Row(wb1.rows));
  }
  private rmsBatch(xBuf: GPUBuffer, wBuf: GPUBuffer, oBuf: GPUBuffer, n: number, stride: number): void {
    this.bop('RMS', this.P.rmsb, [
      this.uniform([n, stride, { f: this.cfg.rmsEps }, 0]),
      this.batchDyn, xBuf, wBuf, oBuf,
    ], [PREFILL_BATCH, 1, 1]);
  }

  private buildPlan(): void {
    const { cfg, b } = this;
    this.ops = [];
    this.batchOps = [];
    this.layerStart = [];
    this.batchLayerStart = [];
    const siluMode = (cfg.flags & FLAG.SILU) ? 1 : 0;
    const qknorm = (cfg.flags & FLAG.QKNORM) ? 1 : 0;
    const kvWorkItems = this.useKvFp16 ? (cfg.kvDim >>> 1) : cfg.kvDim;
    const ropeThreads = cfg.nHeads + cfg.nKvHeads + kvWorkItems;
    const ropeGroups = Math.ceil(ropeThreads / 64);

    for (let l = 0; l < this.nLayers; l++) {
      this.curLayer = l;
      this.trackTarget = this.layerOwnedBuffers[l];
      this.layerStart.push(this.ops.length);
      this.batchLayerStart.push(this.batchOps.length);
      const W = this.W.layers[l], layerOff = l * cfg.maxSeq * cfg.kvDim;
      const vres = (cfg.flags & FLAG.VRES) ? (l === 0 ? 1 : 2) : 0;
      const invSqrtHd = 1 / Math.fround(Math.sqrt(cfg.headDim));

      // ---- Single-token decode ops (4-row vectorized GEMV + Online FlashDecoding) ----
      this.rms(b.x, W.rmsAtt, b.xn, cfg.dModel);
      this.gemvQkv(W.wqkv, b.xn, b.q, b.k, b.v);
      this.op('RoPE', this.P.ropeKv, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, qknorm, { f: cfg.rmsEps }, cfg.maxSeq, layerOff, vres]),
        this.dyn, b.q, b.k, b.v, b.v0, b.rcos, b.rsin, b.kc, b.vc,
      ], [ropeGroups, 1, 1]);
      this.op('Attn', this.P.att, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, cfg.maxSeq, layerOff, { f: invSqrtHd }, 0, 0]),
        this.dyn, b.q, b.kc, b.vc, b.ao,
      ], [cfg.nHeads, 1, 1]);
      let woIn = b.ao;
      if (cfg.subln) { this.rms(b.ao, W.rmsSubAtt!, b.ao2, cfg.qDim); woIn = b.ao2; }
      this.gemv('Wo', W.wo, woIn, b.x, true);

      this.rms(b.x, W.rmsFfn, b.xn, cfg.dModel);
      this.gemvFfnGlu(W.w1, W.w3, b.xn, b.h1, siluMode);
      let w2In = b.h1;
      if (cfg.subln) { this.rms(b.h1, W.rmsSubFfn!, b.h2, cfg.dFf); w2In = b.h2; }
      this.gemv('W2', W.w2, w2In, b.x, true);

      // ---- True B<=16 batched prefill ops (weights read ONCE per 16 tokens) ----
      this.rmsBatch(this.batchX, W.rmsAtt, this.batchXn, cfg.dModel, this.xStride);
      this.gemmQkvBatch(W.wqkv, this.batchXn, this.batchQ, this.batchK, this.batchV);
      this.bop('RoPE', this.P.ropeKvb, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, qknorm, { f: cfg.rmsEps }, cfg.maxSeq, layerOff, vres, this.qStride, this.kvStride, 0, 0]),
        this.batchDyn, this.batchQ, this.batchK, this.batchV, this.batchV0, b.rcos, b.rsin, b.kc, b.vc,
      ], [ropeGroups, PREFILL_BATCH, 1]);
      this.bop('Attn', this.P.attb, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, cfg.maxSeq, layerOff, { f: invSqrtHd }, this.qStride, 0]),
        this.batchDyn, this.batchQ, b.kc, b.vc, this.batchAo,
      ], [cfg.nHeads, PREFILL_BATCH, 1]);
      let bWoIn = this.batchAo;
      if (cfg.subln) {
        this.rmsBatch(this.batchAo, W.rmsSubAtt!, this.batchAo2!, cfg.qDim, this.qStride);
        bWoIn = this.batchAo2!;
      }
      this.gemmBatch('Wo', W.wo, bWoIn, this.qStride, this.batchX, this.xStride, true);

      this.rmsBatch(this.batchX, W.rmsFfn, this.batchXn, cfg.dModel, this.xStride);
      this.gemmFfnBatch(W.w1, W.w3, this.batchXn, this.batchH1, siluMode);
      let bW2In = this.batchH1;
      if (cfg.subln) {
        this.rmsBatch(this.batchH1, W.rmsSubFfn!, this.batchH2!, cfg.dFf, this.ffStride);
        bW2In = this.batchH2!;
      }
      this.gemmBatch('W2', W.w2, bW2In, this.ffStride, this.batchX, this.xStride, true);
    }
    this.layerOps = this.ops.length;
    this.layerStart.push(this.layerOps);
    this.batchLayerStart.push(this.batchOps.length);
    this.curLayer = -1;
    this.headLogitsOps = this.layerOps;
    if (this.withHead) {
      this.trackTarget = this.headOwnedBuffers;
      this.rms(b.x, this.W.rmsFinal!, b.xn, cfg.dModel);
      this.gemv('LMH', this.W.head!, b.xn, b.logits, false);
      this.headLogitsOps = this.ops.length;
      const softcap = (cfg.flags & FLAG.SOFTCAP) ? 1 : 0;
      this.op('Arg', this.P.arg, [
        this.uniform([cfg.vocab, softcap, 0, 0]),
        this.argDyn, b.logits, b.recent, b.argOut,
      ], [1, 1, 1]);
    }
    this.trackTarget = null;
  }

  /** Detach `embTable` from any raw `.sil` ArrayBuffer (compressing >64 MiB tables to FP16 automatically). */
  detachHostBuffer(sharedTable?: TokenEmbedTable): TokenEmbedTable {
    if (sharedTable) {
      this.embTable = sharedTable;
      return this.embTable;
    }
    return this.embTable.detach();
  }

  private freeBurstResources(): void {
    for (const bf of [this.burstEmb, this.burstStepDyn, this.burstPosStaging, this.burstArgStaging, this.burstStepStaging]) {
      this.freeBuffer(bf);
    }
    this.burstEmb = null;
    this.burstStepDyn = null;
    this.burstPosStaging = null;
    this.burstArgStaging = null;
    this.burstStepStaging = null;
    this.burstEmbedBind = null;
  }

  /** Destroy GPU weight/uniform buffers for layers `[keepLayers, nLayers)` (and optional `lm_head`). */
  trimLayers(keepLayers: number, keepHead: boolean): void {
    const targetL = Math.max(0, Math.min(this.nLayers, keepLayers));
    if (targetL === 0 && !keepHead) {
      this.destroy();
      this.nLayers = 0;
      this.withHead = false;
      this.layerOps = 0;
      this.headLogitsOps = 0;
      return;
    }
    for (let l = targetL; l < this.nLayers; l++) {
      for (const b of this.layerOwnedBuffers[l]) this.freeBuffer(b);
    }
    this.layerOwnedBuffers.length = targetL;
    this.W.layers.length = targetL;

    const allowHead = keepHead && targetL === this.cfg.nLayers;
    if (!allowHead && this.withHead) {
      this.freeBurstResources();
      for (const b of this.headOwnedBuffers) this.freeBuffer(b);
      this.headOwnedBuffers.length = 0;
      this.W.rmsFinal = undefined;
      this.W.head = undefined;
      delete this.b.logits;
      delete this.b.recent;
      delete this.b.argOut;
      this.withHead = false;
    }
    if (targetL < this.nLayers) {
      this.nLayers = targetL;
      this.layerOps = this.layerStart[targetL] ?? 0;
      this.layerStart.length = targetL + 1;
      const bOps = this.batchLayerStart[targetL] ?? 0;
      this.batchOps.length = bOps;
      this.batchLayerStart.length = targetL + 1;
    }
    if (!this.withHead) {
      this.headLogitsOps = this.layerOps;
      this.ops.length = this.layerOps;
    }
    this.allocatedBuffers = this.allocatedBuffers.filter((b) => this.bufferSizes.has(b));
  }

  /** Warm compute pipelines once without requiring `withHead` (works for partial `[0, s)` engines too). */
  async warm(): Promise<void> {
    if (this.nLayers <= 0 && !this.withHead) return;
    if (this.withHead && this.nLayers === this.cfg.nLayers) {
      await this.forwardGreedy(0, 0);
    } else if (this.nLayers > 0) {
      await this.runSegment({ x: this.embed(0), pos: 0, l0: 0, l1: this.nLayers, head: false, read: true });
    }
    this.resetKv();
  }

  /** Number of dispatches per token, by kind (for the debug UI). */
  opCounts(): Record<string, number> {
    const r: Record<string, number> = {};
    for (const o of this.ops) r[o.kind] = (r[o.kind] ?? 0) + 1;
    return r;
  }

  resetKv(): void {
    if (!this.b?.kc || !this.bufferSizes.has(this.b.kc)) return;
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.b.kc); enc.clearBuffer(this.b.vc); enc.clearBuffer(this.b.v0);
    if (this.batchV0 && this.bufferSizes.has(this.batchV0)) enc.clearBuffer(this.batchV0);
    this.device.queue.submit([enc.finish()]);
  }

  destroy(): void {
    this.freeBurstResources();
    for (const b of this.allocatedBuffers) {
      try { b.destroy(); } catch { /* ignore */ }
    }
    this.allocatedBuffers.length = 0;
    this.bufferSizes.clear();
    this.layerOwnedBuffers.length = 0;
    this.headOwnedBuffers.length = 0;
    this.ops.length = 0;
    this.batchOps.length = 0;
    this.gpuBytes = 0;
  }

  private recentDedup = new Uint32Array(MAX_RECENT_PENALTY);
  private setArgDyn(outSlot: number, recent?: Uint32Array, repPenalty = 1.0): void {
    const q = this.device.queue;
    let nRec = 0;
    if (recent && repPenalty > 1.0 && recent.length > 0) {
      for (let i = 0; i < recent.length && nRec < MAX_RECENT_PENALTY; i++) {
        const id = recent[i];
        let dup = false;
        for (let j = 0; j < nRec; j++) { if (this.recentDedup[j] === id) { dup = true; break; } }
        if (!dup) this.recentDedup[nRec++] = id;
      }
    }
    if (nRec > 0) {
      q.writeBuffer(this.b.recent, 0, this.recentDedup.buffer, 0, nRec * 4);
      const dv = new DataView(this.argDynScratch.buffer);
      dv.setUint32(0, outSlot >>> 0, true);
      dv.setUint32(4, nRec >>> 0, true);
      dv.setFloat32(8, repPenalty, true);
      dv.setUint32(12, 0, true);
      q.writeBuffer(this.argDyn, 0, this.argDynScratch);
      this.argDynDirty = true;
    } else if (this.argDynDirty || this.argDynScratch[0] !== (outSlot >>> 0)) {
      this.argDynScratch[0] = outSlot >>> 0;
      this.argDynScratch[1] = 0;
      this.argDynScratch[2] = 0;
      this.argDynScratch[3] = 0;
      q.writeBuffer(this.argDyn, 0, this.argDynScratch);
      this.argDynDirty = false;
    }
  }

  private submit(pos: number, from: number, upTo: number, readSpec: ReadSpec[] | null): void {
    const dev = this.device, q = dev.queue;
    this.dynScratch[0] = Math.min(Math.max(pos, 0), this.cfg.maxSeq - 1);
    q.writeBuffer(this.dyn, 0, this.dynScratch);
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = from; i < upTo; i++) {
      const op = this.ops[i];
      pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups);
    }
    pass.end();
    if (readSpec) {
      for (const r of readSpec) enc.copyBufferToBuffer(r.src, r.srcOffset ?? 0, this.readback, r.dstOffset, r.bytes);
    }
    q.submit([enc.finish()]);
  }
  private async read(bytes: number): Promise<Float32Array> {
    await awaitGpu(this.device, this.readback.mapAsync(GPUMapMode.READ, 0, bytes));
    const out = new Float32Array(this.readback.getMappedRange(0, bytes).slice(0));
    this.readback.unmap();
    return out;
  }
  private async readU32(): Promise<number> {
    await awaitGpu(this.device, this.readback.mapAsync(GPUMapMode.READ, 0, 4));
    const tok = new Uint32Array(this.readback.getMappedRange(0, 4))[0];
    this.readback.unmap();
    return tok;
  }
  private setX(x: Float32Array): void {
    this.device.queue.writeBuffer(this.b.x, 0, x.buffer as ArrayBuffer, x.byteOffset, x.byteLength);
  }
  embed(token: number): Float32Array {
    return this.embTable.row(token);
  }

  /** Hybrid entry point: run the GPU layers on hidden state `x`; resolves to the new hidden state (+V0 for value-residual models). */
  async runLayers(x: Float32Array, pos: number): Promise<{ x: Float32Array; v0: Float32Array | null }> {
    const c = this.cfg, vres = !!(c.flags & FLAG.VRES);
    this.setX(x);
    const spec: ReadSpec[] = [{ src: this.b.x, dstOffset: 0, bytes: c.dModel * 4 }];
    if (vres) spec.push({ src: this.b.v0, dstOffset: c.dModel * 4, bytes: c.kvDim * 4 });
    this.submit(pos, 0, this.layerOps, spec);
    const out = await this.read((c.dModel + (vres ? c.kvDim : 0)) * 4);
    return { x: out.subarray(0, c.dModel), v0: vres ? out.subarray(c.dModel) : null };
  }

  /**
   * 10-bucket Shale decode profile (`Emb`, `RMS`, `Wqkv`, `RoPE`, `Attn`, `Wo`, `FFN`, `W2`, `LMH`, `Arg`).
   * Uses GPU `timestamp-query` when available (and `2 * nOps <= 4096`), else batched per-bucket wall-clock.
   */
  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    return this.profileSegment({ x: this.embed(token), pos, l0: 0, l1: this.nLayers, head: this.withHead });
  }

  async profileSegment(o: { x: Float32Array; pos: number; l0: number; l1: number; head: boolean }): Promise<ProfileResult> {
    const dev = this.device, c = this.cfg;
    const vres = !!(c.flags & FLAG.VRES);
    if (o.head) this.setArgDyn(0);
    const from = this.layerStart[o.l0], to = o.head ? this.ops.length : this.layerStart[o.l1];
    const slice = this.ops.slice(from, to), n = slice.length;
    const nL = Math.max(0, o.l1 - o.l0);
    const approxWeights = nL * (2 * c.dModel * c.qDim + 2 * c.dModel * c.kvDim + 3 * c.dModel * c.dFf) + (o.head ? c.dModel * c.vocab : 0);

    const embReps = Math.max(1, Math.min(64, Math.round(2_000_000 / Math.max(256, c.dModel))));
    this.dynScratch[0] = Math.min(Math.max(o.pos, 0), c.maxSeq - 1);
    const tEmb0 = performance.now();
    for (let r = 0; r < embReps; r++) {
      this.setX(o.x);
      dev.queue.writeBuffer(this.dyn, 0, this.dynScratch);
    }
    const embMs = (performance.now() - tEmb0) / embReps;

    const xBytes = this.xStride * 4, v0Bytes = this.kvStride * 4;
    const xSave = dev.createBuffer({ size: Math.max(16, xBytes), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const v0Save = vres ? dev.createBuffer({ size: Math.max(16, v0Bytes), usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }) : null;
    {
      const encInit = dev.createCommandEncoder();
      encInit.copyBufferToBuffer(this.b.x, 0, xSave, 0, xBytes);
      if (v0Save) encInit.copyBufferToBuffer(this.b.v0, 0, v0Save, 0, v0Bytes);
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
          enc.copyBufferToBuffer(xSave, 0, this.b.x, 0, xBytes);
          if (v0Save) enc.copyBufferToBuffer(v0Save, 0, this.b.v0, 0, v0Bytes);
        }
        const base = 2 * r * n;
        slice.forEach((op, i) => {
          const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: base + 2 * i, endOfPassWriteIndex: base + 2 * i + 1 } });
          pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups); pass.end();
        });
      }
      enc.resolveQuerySet(qs, 0, qCount, resolve, 0);
      enc.copyBufferToBuffer(resolve, 0, out, 0, 8 * qCount);
      if (o.head) enc.copyBufferToBuffer(this.b.argOut, 0, this.readback, 0, 4);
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
        ef.copyBufferToBuffer(xSave, 0, this.b.x, 0, 16);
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
        enc.copyBufferToBuffer(xSave, 0, this.b.x, 0, xBytes);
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
      encClean.copyBufferToBuffer(xSave, 0, this.b.x, 0, xBytes);
      if (v0Save) encClean.copyBufferToBuffer(v0Save, 0, this.b.v0, 0, v0Bytes);
      const passClean = encClean.beginComputePass();
      for (const op of slice) { passClean.setPipeline(op.pipeline); passClean.setBindGroup(0, op.bind); passClean.dispatchWorkgroups(...op.groups); }
      passClean.end();
      if (o.head) encClean.copyBufferToBuffer(this.b.argOut, 0, this.readback, 0, 4);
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
      await this.readU32();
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

  /** Read the hidden state (and V0) currently in GPU memory, e.g. after profileToken. */
  async readHidden(): Promise<{ x: Float32Array; v0: Float32Array | null }> {
    const c = this.cfg, vres = !!(c.flags & FLAG.VRES);
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.b.x, 0, this.readback, 0, c.dModel * 4);
    if (vres) enc.copyBufferToBuffer(this.b.v0, 0, this.readback, c.dModel * 4, c.kvDim * 4);
    this.device.queue.submit([enc.finish()]);
    const out = await this.read((c.dModel + (vres ? c.kvDim : 0)) * 4);
    return { x: out.subarray(0, c.dModel), v0: vres ? out.subarray(c.dModel) : null };
  }

  /** Wait for all submitted GPU work. */
  async idle(): Promise<void> { await awaitGpu(this.device, this.device.queue.onSubmittedWorkDone()); }

  /**
   * Run layers [l0, l1) on hidden state `x` (optionally followed by final norm + lm_head when `head`).
   * Uses `this.headLogitsOps` so raw pre-softcap logits are returned to HybridEngine without double softcap.
   */
  async runSegment(o: { x: Float32Array; pos: number; l0: number; l1: number; head: boolean; read: boolean; wait?: boolean }):
      Promise<{ x?: Float32Array; v0?: Float32Array | null; logits?: Float32Array }> {
    const c = this.cfg, vres = !!(c.flags & FLAG.VRES);
    if (o.head && (!this.withHead || o.l1 !== this.nLayers)) throw new Error('webgpu: head requires the full layer range and an engine built with lm_head');
    this.setX(o.x);
    const from = this.layerStart[o.l0], to = o.head ? this.headLogitsOps : this.layerStart[o.l1];
    const spec: ReadSpec[] = [];
    if (o.head) spec.push({ src: this.b.logits, dstOffset: 0, bytes: c.vocab * 4 });
    else if (o.read) {
      spec.push({ src: this.b.x, dstOffset: 0, bytes: c.dModel * 4 });
      if (vres) spec.push({ src: this.b.v0, dstOffset: c.dModel * 4, bytes: c.kvDim * 4 });
    }
    this.submit(o.pos, from, to, spec.length ? spec : null);
    if (o.head) return { logits: await this.read(c.vocab * 4) };
    if (o.read) {
      const out = await this.read((c.dModel + (vres ? c.kvDim : 0)) * 4);
      return { x: out.subarray(0, c.dModel), v0: vres ? out.subarray(c.dModel) : null };
    }
    if (o.wait) await this.idle();
    return {};
  }

  /** KV migration: copy of the first `n` positions of a layer's K/V cache (transparently unpacks `KV-FP16` when active). */
  async readKv(layer: number, n: number): Promise<{ k: Float32Array; v: Float32Array }> {
    const all = await this.readKvRange(layer, layer + 1, 0, n);
    const len = n * this.cfg.kvDim;
    return { k: all.subarray(0, len), v: all.subarray(len, len * 2) };
  }
  async readKvRange(l0: number, l1: number, startPos: number, count: number): Promise<Float32Array> {
    const nL = Math.max(0, l1 - l0);
    if (nL === 0 || count <= 0) return new Float32Array(0);
    const c = this.cfg;
    const elemBytes = this.useKvFp16 ? 2 : 4;
    const sliceBytes = count * c.kvDim * elemBytes;
    const layerStrideBytes = c.maxSeq * c.kvDim * elemBytes;
    const posOffBytes = startPos * c.kvDim * elemBytes;
    const totalBytes = nL * 2 * sliceBytes;
    const stage = this.device.createBuffer({ size: Math.max(16, totalBytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    for (let i = 0; i < nL; i++) {
      const srcOff = (l0 + i) * layerStrideBytes + posOffBytes;
      const dstOff = i * 2 * sliceBytes;
      enc.copyBufferToBuffer(this.b.kc, srcOff, stage, dstOff, sliceBytes);
      enc.copyBufferToBuffer(this.b.vc, srcOff, stage, dstOff + sliceBytes, sliceBytes);
    }
    this.device.queue.submit([enc.finish()]);
    await awaitGpu(this.device, stage.mapAsync(GPUMapMode.READ, 0, totalBytes));
    let outF32: Float32Array;
    if (this.useKvFp16) {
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
  writeKv(layer: number, k: Float32Array, v: Float32Array, n: number): void {
    this.writeKvSlice(layer, 0, n, k, v);
  }
  writeKvSlice(layer: number, startPos: number, count: number, k: Float32Array, v: Float32Array): void {
    if (count <= 0) return;
    const c = this.cfg;
    const elems = count * c.kvDim;
    if (this.useKvFp16) {
      const off = (layer * c.maxSeq + startPos) * c.kvDim * 2;
      const k16 = new Uint16Array(elems), v16 = new Uint16Array(elems);
      for (let i = 0; i < elems; i++) {
        k16[i] = fp32ToFp16Bits(k[i]);
        v16[i] = fp32ToFp16Bits(v[i]);
      }
      this.device.queue.writeBuffer(this.b.kc, off, k16.buffer, 0, k16.byteLength);
      this.device.queue.writeBuffer(this.b.vc, off, v16.buffer, 0, v16.byteLength);
      return;
    }
    const off = (layer * c.maxSeq + startPos) * c.kvDim * 4;
    const bytes = elems * 4;
    this.device.queue.writeBuffer(this.b.kc, off, k.buffer as ArrayBuffer, k.byteOffset, bytes);
    this.device.queue.writeBuffer(this.b.vc, off, v.buffer as ArrayBuffer, v.byteOffset, bytes);
  }

  private ensurePipeReadback(minCap: number): void {
    if (this.pipeCap >= minCap && this.pipeOut[0] && this.pipeOut[1]) return;
    const cap = Math.max(16, minCap);
    const c = this.cfg;
    const vres = !!(c.flags & FLAG.VRES);
    const strideFloats = c.dModel + (vres ? c.kvDim : 0);
    const outBytes = Math.max(16, cap * strideFloats * 4);
    for (const old of this.pipeOut) { if (old) this.freeBuffer(old); }
    const mk = (size: number, label: string): GPUBuffer => {
      const actual = Math.max(16, size);
      const b = this.device.createBuffer({ size: actual, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label });
      this.allocatedBuffers.push(b);
      this.bufferSizes.set(b, actual);
      this.gpuBytes += actual;
      return b;
    };
    this.pipeOut = [mk(outBytes, 'pipe_out0'), mk(outBytes, 'pipe_out1')];
    this.pipeCap = cap;
  }

  /**
   * Submit a micro-batch of `count` prefill tokens across GPU layers `[0, l1)` using the true `B <= 16`
   * batched GEMM prefill pipeline (reading weights ONCE per up to 16 tokens!) and initiate async readback.
   */
  submitPrefillChunk(
    slot: 0 | 1,
    tokens: ArrayLike<number>,
    tokOffset: number,
    count: number,
    startPos: number,
    l1: number,
  ): { promise: Promise<void>; readAndUnmap: () => Float32Array } {
    const c = this.cfg;
    const vres = !!(c.flags & FLAG.VRES);
    this.ensurePipeReadback(count);
    const stage = this.pipeOut[slot]!;
    const xBytes = c.dModel * 4;
    const v0Bytes = c.kvDim * 4;
    const strideBytes = xBytes + (vres ? v0Bytes : 0);
    const upToBatch = this.batchLayerStart[l1];
    const q = this.device.queue;

    for (let off = 0; off < count; off += PREFILL_BATCH) {
      const bCnt = Math.min(PREFILL_BATCH, count - off);
      const host = this.batchXHostScratch;
      for (let i = 0; i < bCnt; i++) {
        const base = i * this.xStride;
        this.embTable.row(tokens[tokOffset + off + i], host.subarray(base, base + c.dModel));
        if (this.xStride > c.dModel) host.fill(0, base + c.dModel, base + this.xStride);
      }
      q.writeBuffer(this.batchX, 0, host.buffer as ArrayBuffer, 0, bCnt * this.xStride * 4);
      this.batchDynScratch[0] = Math.min(Math.max(startPos + off, 0), c.maxSeq - 1);
      this.batchDynScratch[1] = bCnt >>> 0;
      q.writeBuffer(this.batchDyn, 0, this.batchDynScratch);

      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (let opIdx = 0; opIdx < upToBatch; opIdx++) {
        const op = this.batchOps[opIdx];
        pass.setPipeline(op.pipeline);
        pass.setBindGroup(0, op.bind);
        pass.dispatchWorkgroups(...op.groups);
      }
      pass.end();
      for (let i = 0; i < bCnt; i++) {
        const dstBase = (off + i) * strideBytes;
        enc.copyBufferToBuffer(this.batchX, i * this.xStride * 4, stage, dstBase, xBytes);
        if (vres) enc.copyBufferToBuffer(this.batchV0, i * this.kvStride * 4, stage, dstBase + xBytes, v0Bytes);
      }
      q.submit([enc.finish()]);
    }
    const totalOutBytes = count * strideBytes;
    const promise = awaitGpu(this.device, stage.mapAsync(GPUMapMode.READ, 0, totalOutBytes));
    return {
      promise,
      readAndUnmap: (): Float32Array => {
        const copy = new Float32Array(stage.getMappedRange(0, totalOutBytes).slice(0));
        stage.unmap();
        return copy;
      },
    };
  }

  /** Lazily initialize GPU-resident `embTable` + uniform staging for multi-token GPU decode bursts (`<= 32 MiB`). */
  private ensureBurstResources(): boolean {
    if (!this.withHead || this.nLayers !== this.cfg.nLayers) return false;
    if (this.burstEmbedBind) return true;
    if (this.embTable.byteLength > MAX_GPU_EMB_BYTES || this.embTable.byteLength > this.maxBindingBytes) return false;
    const c = this.cfg;
    this.trackTarget = null;
    const isF16 = this.embTable.isFp16 ? 1 : 0;
    this.burstEmb = isF16
      ? this.upload(this.embTable.f16!, 'burst_emb_f16')
      : this.upload(this.embTable.f32!, 'burst_emb_f32');
    this.burstStepDyn = this.buf(16, USAGE_UNIFORM, 'burst_step_dyn');
    this.burstPosStaging = this.buf(MAX_BURST_STEPS * 16, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'burst_pos_stg');
    this.burstArgStaging = this.buf(MAX_BURST_STEPS * 16, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'burst_arg_stg');
    this.burstStepStaging = this.buf(MAX_BURST_STEPS * 16, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'burst_step_stg');

    const argStg = new Uint32Array(MAX_BURST_STEPS * 4);
    const stepStg = new Uint32Array(MAX_BURST_STEPS * 4);
    for (let s = 0; s < MAX_BURST_STEPS; s++) {
      argStg[s * 4] = s;
      stepStg[s * 4] = Math.max(0, s - 1);
    }
    this.device.queue.writeBuffer(this.burstArgStaging, 0, argStg);
    this.device.queue.writeBuffer(this.burstStepStaging, 0, stepStg);

    const stepParams = this.uniform([c.dModel, c.vocab, isF16, 0]);
    this.burstEmbedBind = this.device.createBindGroup({
      layout: this.P.embStep.getBindGroupLayout(0),
      entries: [stepParams, this.burstStepDyn, this.burstEmb, this.b.argOut, this.b.x].map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    return true;
  }

  /** Fast single-step greedy decode: runs GPU `ARGMAX` (+ optional softcap / rep-penalty) and reads back 4 bytes. */
  async forwardGreedy(token: number, pos: number, recent?: Uint32Array, repPenalty = 1.0): Promise<number> {
    if (!this.withHead) throw new Error('webgpu: engine built without lm_head');
    this.setX(this.embed(token));
    this.setArgDyn(0, recent, repPenalty);
    this.submit(pos, 0, this.ops.length, [{ src: this.b.argOut, dstOffset: 0, bytes: 4 }]);
    return this.readU32();
  }

  /**
   * Multi-token greedy decode burst: executes `steps` consecutive greedy decode tokens back-to-back on the GPU
   * inside one command encoder (eliminating `steps - 1` `mapAsync` round-trips when `embTable <= 32 MiB`).
   */
  async forwardBurst(token: number, startPos: number, steps: number): Promise<Int32Array> {
    if (!this.withHead) throw new Error('webgpu: engine built without lm_head');
    if (steps <= 0) return new Int32Array(0);
    if (steps === 1) return Int32Array.of(await this.forwardGreedy(token, startPos));
    if (!this.ensureBurstResources()) {
      const out = new Int32Array(steps);
      let tok = token;
      for (let s = 0; s < steps; s++) {
        tok = await this.forwardGreedy(tok, startPos + s);
        out[s] = tok;
      }
      return out;
    }

    const c = this.cfg;
    const out = new Int32Array(steps);
    let curTok = token;
    let curPos = startPos;
    let done = 0;
    const posWords = new Uint32Array(MAX_BURST_STEPS * 4);
    const embedGroups = Math.ceil(c.dModel / 64);

    while (done < steps) {
      const k = Math.min(MAX_BURST_STEPS, steps - done);
      for (let s = 0; s < k; s++) {
        posWords[s * 4] = Math.min(Math.max(curPos + s, 0), c.maxSeq - 1);
      }
      const q = this.device.queue;
      this.setX(this.embed(curTok));
      q.writeBuffer(this.burstPosStaging!, 0, posWords.buffer, 0, k * 16);

      const enc = this.device.createCommandEncoder();
      for (let s = 0; s < k; s++) {
        enc.copyBufferToBuffer(this.burstPosStaging!, s * 16, this.dyn, 0, 16);
        enc.copyBufferToBuffer(this.burstArgStaging!, s * 16, this.argDyn, 0, 16);
        if (s > 0) {
          enc.copyBufferToBuffer(this.burstStepStaging!, s * 16, this.burstStepDyn!, 0, 16);
        }
        const pass = enc.beginComputePass();
        if (s > 0) {
          pass.setPipeline(this.P.embStep);
          pass.setBindGroup(0, this.burstEmbedBind!);
          pass.dispatchWorkgroups(embedGroups, 1, 1);
        }
        for (let i = 0; i < this.ops.length; i++) {
          const op = this.ops[i];
          pass.setPipeline(op.pipeline);
          pass.setBindGroup(0, op.bind);
          pass.dispatchWorkgroups(...op.groups);
        }
        pass.end();
      }
      const readBytes = k * 4;
      enc.copyBufferToBuffer(this.b.argOut, 0, this.readback, 0, readBytes);
      q.submit([enc.finish()]);
      this.argDynDirty = true;

      await awaitGpu(this.device, this.readback.mapAsync(GPUMapMode.READ, 0, readBytes));
      const chunk = new Int32Array(this.readback.getMappedRange(0, readBytes).slice(0));
      this.readback.unmap();
      out.set(chunk, done);
      curTok = chunk[k - 1];
      curPos += k;
      done += k;
    }
    return out;
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    if (!this.withHead) throw new Error('webgpu: engine built without lm_head');
    this.setX(this.embed(token));
    this.setArgDyn(0);
    const logitBytes = this.cfg.vocab * 4;
    this.submit(pos, 0, this.ops.length, [
      { src: this.b.argOut, dstOffset: 0, bytes: 4 },
      { src: this.b.logits, dstOffset: 16, bytes: logitBytes },
    ]);
    const totalBytes = 16 + logitBytes;
    await awaitGpu(this.device, this.readback.mapAsync(GPUMapMode.READ, 0, totalBytes));
    const mapped = this.readback.getMappedRange(0, totalBytes);
    const bestTok = new Uint32Array(mapped, 0, 1)[0];
    const logits = new Float32Array(mapped.slice(16, 16 + logitBytes));
    this.readback.unmap();
    return { token: bestTok, logits };
  }

  /**
   * True `B <= 16` batched WGSL prefill: processes up to 16 prompt tokens simultaneously per compute pass
   * (reading all layer weights ONCE per 16 tokens instead of 16 times!).
   */
  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    const n = tokens.length;
    if (n === 0) return;
    if (start + n > this.cfg.maxSeq) throw new Error('webgpu: prefill beyond max_seq_len');
    const c = this.cfg;
    const q = this.device.queue;

    if (n === 1) {
      this.setX(this.embed(tokens[0]));
      this.submit(start, 0, this.layerOps, null);
      await awaitGpu(this.device, q.onSubmittedWorkDone());
      return;
    }

    const totalBatchOps = this.batchOps.length;
    const host = this.batchXHostScratch;
    for (let off = 0; off < n; off += PREFILL_BATCH) {
      const cnt = Math.min(PREFILL_BATCH, n - off);
      for (let i = 0; i < cnt; i++) {
        const base = i * this.xStride;
        this.embTable.row(tokens[off + i], host.subarray(base, base + c.dModel));
        if (this.xStride > c.dModel) host.fill(0, base + c.dModel, base + this.xStride);
      }
      q.writeBuffer(this.batchX, 0, host.buffer as ArrayBuffer, 0, cnt * this.xStride * 4);
      this.batchDynScratch[0] = Math.min(Math.max(start + off, 0), c.maxSeq - 1);
      this.batchDynScratch[1] = cnt >>> 0;
      q.writeBuffer(this.batchDyn, 0, this.batchDynScratch);

      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      for (let opIdx = 0; opIdx < totalBatchOps; opIdx++) {
        const op = this.batchOps[opIdx];
        pass.setPipeline(op.pipeline);
        pass.setBindGroup(0, op.bind);
        pass.dispatchWorkgroups(...op.groups);
      }
      pass.end();
      q.submit([enc.finish()]);
    }
    await awaitGpu(this.device, q.onSubmittedWorkDone());
  }
}

/** Split kernels/webgpu_infer.wgsl into its `// @kernel NAME` sections. */
export function parseKernels(src: string): Record<string, string> {
  const out: Record<string, string> = {};
  const parts = src.split(/^\/\/ @kernel (\w+)\s*$/m);
  for (let i = 1; i < parts.length; i += 2) out[parts[i]] = parts[i + 1];
  return out;
}
