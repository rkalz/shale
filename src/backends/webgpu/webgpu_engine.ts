// WebGPU engine (Wave 4): runs transformer layers [0, nLayers) (+ optional lm_head & GPU ARGMAX)
// using fused WGSL dispatches (7 dispatches/layer: RMS -> Wqkv -> RoPE+KV -> Attn -> Wo+Add -> RMS -> FFN_GLU -> W2+Add),
// coalesced u32/vec4<f32> Q4_0 & magic-div T158 kernels, optional WGSL `subgroups` reductions,
// single-submit batched prefill, 4-byte GPU-side ARGMAX (`forwardGreedy`), and multi-token GPU decode bursts (`forwardBurst`).
import { parseSil, ropeTables, FLAG, QUANT, type SilConfig, type SilMatrix, type SilModel } from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type ProfileResult } from '../web_backend.js';
import { awaitGpu } from './webgpu_device.js';

const USAGE_STORAGE = 0x80 | 0x08 | 0x04; // STORAGE | COPY_DST | COPY_SRC
const USAGE_UNIFORM = 0x40 | 0x08;        // UNIFORM | COPY_DST
const MAX_RECENT_PENALTY = 64;
const MAX_BURST_STEPS = 32;
const MAX_GPU_EMB_BYTES = 32 * 1024 * 1024;

type Word = number | { f: number };
interface MatBufs { w?: GPUBuffer; qs?: GPUBuffer; sc?: GPUBuffer }
interface LayerBufs {
  rmsAtt: GPUBuffer; rmsFfn: GPUBuffer; rmsSubAtt?: GPUBuffer; rmsSubFfn?: GPUBuffer;
  wqkv: MatBufs; wo: MatBufs; w1: MatBufs; w3: MatBufs; w2: MatBufs;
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
  /** optional pre-extracted `token_emb` table shared with HybridEngine */
  tokEmb?: Float32Array;
  /** copy `token_emb` into a standalone Float32Array so the full `.sil` ArrayBuffer can be GC'd */
  detachHostBuffer?: boolean;
}

const TREE_RED_64 = `  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let red0 = red[0];`;

const SUBGROUP_RED_64 = `  let _sgs = subgroupAdd(acc);
  if (sg_lane == 0u) { red[lane / sg_size] = _sgs; }
  workgroupBarrier();
  var red0 = 0.0;
  if (lane == 0u) {
    let _nsg = (64u + sg_size - 1u) / sg_size;
    for (var _k = 0u; _k < _nsg; _k = _k + 1u) { red0 = red0 + red[_k]; }
  }`;

const TREE_GATE_64 = `  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let gate = red[0];`;

const SUBGROUP_GATE_64 = `  let _sgs1 = subgroupAdd(acc);
  if (sg_lane == 0u) { red[lane / sg_size] = _sgs1; }
  workgroupBarrier();
  if (lane == 0u) {
    var _sum1 = 0.0;
    let _nsg1 = (64u + sg_size - 1u) / sg_size;
    for (var _k1 = 0u; _k1 < _nsg1; _k1 = _k1 + 1u) { _sum1 = _sum1 + red[_k1]; }
    red[0] = _sum1;
  }
  workgroupBarrier();
  let gate = red[0];`;

const TREE_GATE_T158_64 = `  red[lane] = acc;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s >> 1u) {
    if (lane < s) { red[lane] = red[lane] + red[lane + s]; }
    workgroupBarrier();
  }
  let gate = red[0] * half_at_1(row);`;

const SUBGROUP_GATE_T158_64 = `  let _sgs1 = subgroupAdd(acc);
  if (sg_lane == 0u) { red[lane / sg_size] = _sgs1; }
  workgroupBarrier();
  if (lane == 0u) {
    var _sum1 = 0.0;
    let _nsg1 = (64u + sg_size - 1u) / sg_size;
    for (var _k1 = 0u; _k1 < _nsg1; _k1 = _k1 + 1u) { _sum1 = _sum1 + red[_k1]; }
    red[0] = _sum1;
  }
  workgroupBarrier();
  let gate = red[0] * half_at_1(row);`;

function adaptSubgroups64(code: string): string {
  const sig = 'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {';
  if (!code.includes(sig) || !code.includes(TREE_RED_64)) return code;
  let out = 'enable subgroups;\n' + code.replace(
    sig,
    'fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(subgroup_invocation_id) sg_lane: u32, @builtin(subgroup_size) sg_size: u32) {',
  );
  if (out.includes(TREE_GATE_T158_64)) out = out.replace(TREE_GATE_T158_64, SUBGROUP_GATE_T158_64);
  else if (out.includes(TREE_GATE_64)) out = out.replace(TREE_GATE_64, SUBGROUP_GATE_64);
  out = out.replace(TREE_RED_64, SUBGROUP_RED_64);
  return out;
}

export class WebGpuEngine implements Engine {
  name = 'webgpu';
  gpuBytes = 0;
  device!: GPUDevice;
  cfg!: SilConfig;
  tokEmb!: Float32Array;
  nLayers = 0;
  withHead = false;
  layerOps = 0;
  headLogitsOps = 0;
  useSubgroups = false;
  private b!: Record<string, GPUBuffer>;
  private W!: { layers: LayerBufs[]; rmsFinal?: GPUBuffer; head?: MatBufs };
  private P!: Record<string, GPUComputePipeline>;
  private kernels: Record<string, string> = {};
  private ops: Op[] = [];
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
  private argDyn!: GPUBuffer;
  private argDynScratch = new Uint32Array(4);
  private argDynDirty = false;
  private readback!: GPUBuffer;
  private pipeCap = 0;
  private pipeXIn: GPUBuffer | null = null;
  private pipeDynIn: GPUBuffer | null = null;
  private pipeOut: [GPUBuffer | null, GPUBuffer | null] = [null, null];
  private pipeXScratch: Float32Array | null = null;
  private pipeDynScratch: Uint32Array | null = null;

  // Lazy multi-token GPU burst resources (`tokEmb <= 32 MiB`)
  private burstEmb: GPUBuffer | null = null;
  private burstStepDyn: GPUBuffer | null = null;
  private burstPosStaging: GPUBuffer | null = null;
  private burstArgStaging: GPUBuffer | null = null;
  private burstStepStaging: GPUBuffer | null = null;
  private burstEmbedBind: GPUBindGroup | null = null;

  static async create(device: GPUDevice, sil: ArrayBuffer | SilModel, opts: WebGpuOptions = {}): Promise<WebGpuEngine> {
    const self = new WebGpuEngine();
    self.device = device;
    const model = 'cfg' in sil ? sil : parseSil(sil);
    const cfg = self.cfg = model.cfg;
    self.nLayers = opts.nLayers ?? cfg.nLayers;
    self.withHead = opts.head ?? (self.nLayers === cfg.nLayers);
    self.tokEmb = opts.tokEmb ?? model.tokEmb;
    if (!opts.kernels) throw new Error('webgpu: kernel source missing (pass the contents of kernels/webgpu_infer.wgsl)');
    self.kernels = parseKernels(opts.kernels);
    const pipePromise = self.buildPipelines();
    await self.buildBuffers(model);
    await pipePromise;
    self.buildPlan(model);
    if (opts.detachHostBuffer) self.detachHostBuffer();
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

  /** Concatenate unpadded rows of `[wq, wk, wv]` into a single stacked `[qDim + 2*kvDim, dModel]` GPU matrix. */
  private uploadStackedQkv(wq: SilMatrix, wk: SilMatrix, wv: SilMatrix): MatBufs {
    if (wq.qt === QUANT.FP32) {
      const qLen = wq.rows * wq.cols, kLen = wk.rows * wk.cols, vLen = wv.rows * wv.cols;
      const all = new Float32Array(qLen + kLen + vLen);
      all.set(wq.f32!.subarray(0, qLen), 0);
      all.set(wk.f32!.subarray(0, kLen), qLen);
      all.set(wv.f32!.subarray(0, vLen), qLen + kLen);
      return { w: this.upload(all, 'wqkv_f32') };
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
    return { qs: this.upload(qsAll, 'wqkv_qs'), sc: this.upload(scAll, 'wqkv_sc') };
  }

  private async buildBuffers(model: SilModel): Promise<void> {
    const { cfg } = this;
    const nL = this.nLayers;
    this.trackTarget = null;
    const b: Record<string, GPUBuffer> = {
      x: this.buf(cfg.dModel * 4, USAGE_STORAGE, 'x'),
      xn: this.buf(cfg.dModel * 4, USAGE_STORAGE, 'xn'),
      q: this.buf(cfg.qDim * 4), k: this.buf(cfg.kvDim * 4), v: this.buf(cfg.kvDim * 4), v0: this.buf(cfg.kvDim * 4),
      att: this.buf(cfg.nHeads * cfg.maxSeq * 4), ao: this.buf(cfg.qDim * 4),
      h1: this.buf(cfg.dFf * 4),
      kc: this.buf(Math.max(1, nL) * cfg.maxSeq * cfg.kvDim * 4, USAGE_STORAGE, 'kcache'),
      vc: this.buf(Math.max(1, nL) * cfg.maxSeq * cfg.kvDim * 4, USAGE_STORAGE, 'vcache'),
    };
    if (cfg.subln) {
      b.ao2 = this.buf(cfg.qDim * 4);
      b.h2 = this.buf(cfg.dFf * 4);
    }
    this.b = b;
    // Extra 16 bytes at start of readback allows simultaneous [argOut (4B @ 0), logits (vocab*4B @ 16)] DMA in `forward()`.
    const maxReadBytes = Math.max((cfg.dModel + cfg.kvDim) * 4, this.withHead ? 16 + cfg.vocab * 4 : 64, MAX_BURST_STEPS * 4);
    const rbSize = Math.max(64, Math.ceil(maxReadBytes / 4) * 4);
    this.readback = this.device.createBuffer({ size: rbSize, usage: 0x01 | 0x08, label: 'readback' }); // MAP_READ | COPY_DST
    this.allocatedBuffers.push(this.readback);
    this.bufferSizes.set(this.readback, rbSize);
    this.dyn = this.buf(16, USAGE_UNIFORM, 'dyn');
    this.argDyn = this.buf(16, USAGE_UNIFORM, 'arg_dyn');
    this.device.queue.writeBuffer(this.argDyn, 0, this.argDynScratch);

    const rt = ropeTables(cfg);
    b.rcos = this.upload(rt.cos, 'rope_cos');
    b.rsin = this.upload(rt.sin, 'rope_sin');
    const wbuf = (m: SilMatrix): MatBufs => (m.qt === QUANT.FP32
      ? { w: this.upload(m.f32!) }
      : { qs: this.upload(m.qs!), sc: this.upload(new Uint8Array(m.sc!.buffer, m.sc!.byteOffset, m.sc!.byteLength)) });
    this.W = { layers: [] };
    this.layerOwnedBuffers = [];
    this.headOwnedBuffers = [];
    const inBrowserMain = typeof document !== 'undefined';
    for (let l = 0; l < nL; l++) {
      const owned: GPUBuffer[] = [];
      this.layerOwnedBuffers.push(owned);
      this.trackTarget = owned;
      const L = model.layers[l];
      const o: LayerBufs = {
        rmsAtt: this.upload(L.rmsAtt), rmsFfn: this.upload(L.rmsFfn),
        wqkv: this.uploadStackedQkv(L.wq, L.wk, L.wv),
        wo: wbuf(L.wo), w1: wbuf(L.w1), w3: wbuf(L.w3), w2: wbuf(L.w2),
      };
      if (cfg.subln) { o.rmsSubAtt = this.upload(L.rmsSubAtt!); o.rmsSubFfn = this.upload(L.rmsSubFfn!); }
      this.W.layers.push(o);
      if (inBrowserMain && nL > 6 && (l & 3) === 3) await new Promise((r) => setTimeout(r, 0));
    }
    if (this.withHead) {
      this.trackTarget = this.headOwnedBuffers;
      b.logits = this.buf(cfg.vocab * 4, USAGE_STORAGE, 'logits');
      b.recent = this.buf(MAX_RECENT_PENALTY * 4, USAGE_STORAGE, 'recent_ids');
      b.argOut = this.buf(MAX_BURST_STEPS * 4, USAGE_STORAGE, 'arg_out');
      this.W.rmsFinal = this.upload(model.rmsFinal);
      this.W.head = wbuf(model.head);
    }
    this.trackTarget = null;
  }

  private async buildPipelines(): Promise<void> {
    const dev = this.device;
    const K = this.kernels;

    // Probe whether `enable subgroups;` compiles cleanly on this GPUDevice without validation errors
    let canSubgroups = dev.features.has('subgroups' as GPUFeatureName);
    if (canSubgroups) {
      try {
        dev.pushErrorScope('validation');
        const mod1 = dev.createShaderModule({ code: adaptSubgroups64(K.GEMV_FP32), label: 'sg_probe_gemv' });
        const mod2 = dev.createShaderModule({ code: adaptSubgroups64(K.GEMV_FFN_T158), label: 'sg_probe_ffn' });
        await Promise.all([
          dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod1, entryPoint: 'main' } }),
          dev.createComputePipelineAsync({ layout: 'auto', compute: { module: mod2, entryPoint: 'main' } }),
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

    const [gf, gq, gt, qkvf, qkvq, qkvt, ffnf, ffnq, ffnt, rms, ropeKv, att, arg, embStep] = await Promise.all([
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
      mk(K.ROPE_QK_KV, 'rope_qk_kv'),
      mk(K.ATTENTION, 'attention'),
      mk(K.ARGMAX, 'argmax'),
      mk(K.EMBED_STEP, 'embed_step'),
    ]);
    this.P = {
      [QUANT.FP32]: gf, [QUANT.Q4_0]: gq, [QUANT.T158]: gt,
      [`qkv_${QUANT.FP32}`]: qkvf, [`qkv_${QUANT.Q4_0}`]: qkvq, [`qkv_${QUANT.T158}`]: qkvt,
      [`ffn_${QUANT.FP32}`]: ffnf, [`ffn_${QUANT.Q4_0}`]: ffnq, [`ffn_${QUANT.T158}`]: ffnt,
      rms, ropeKv, att, arg, embStep,
    };
  }

  private op(kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void {
    const bind = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.ops.push({ pipeline, bind, groups, kind, layer: this.curLayer });
  }
  private gemv(kind: string, m: SilMatrix, wb: MatBufs, xBuf: GPUBuffer, yBuf: GPUBuffer, accum = false): void {
    const u = this.uniform([m.rows, m.cols, m.pcols, accum ? 1 : 0]);
    const entries = m.qt === QUANT.FP32 ? [u, xBuf, wb.w!, yBuf] : [u, xBuf, wb.qs!, wb.sc!, yBuf];
    this.op(kind, this.P[m.qt], entries, [Math.min(m.rows, 65535), Math.ceil(m.rows / 65535), 1]);
  }
  private gemvQkv(m: SilMatrix, wb: MatBufs, xBuf: GPUBuffer, qBuf: GPUBuffer, kBuf: GPUBuffer, vBuf: GPUBuffer): void {
    const { cfg } = this;
    const totRows = cfg.qDim + 2 * cfg.kvDim;
    const u = this.uniform([cfg.qDim, cfg.kvDim, m.cols, m.pcols]);
    const entries = m.qt === QUANT.FP32
      ? [u, xBuf, wb.w!, qBuf, kBuf, vBuf]
      : [u, xBuf, wb.qs!, wb.sc!, qBuf, kBuf, vBuf];
    this.op('Wqkv', this.P[`qkv_${m.qt}`], entries, [Math.min(totRows, 65535), Math.ceil(totRows / 65535), 1]);
  }
  private gemvFfnGlu(m1: SilMatrix, wb1: MatBufs, wb3: MatBufs, xBuf: GPUBuffer, yBuf: GPUBuffer, siluMode: number): void {
    const u = this.uniform([m1.rows, m1.cols, m1.pcols, siluMode]);
    const entries = m1.qt === QUANT.FP32
      ? [u, xBuf, wb1.w!, wb3.w!, yBuf]
      : [u, xBuf, wb1.qs!, wb1.sc!, wb3.qs!, wb3.sc!, yBuf];
    this.op('FFN', this.P[`ffn_${m1.qt}`], entries, [Math.min(m1.rows, 65535), Math.ceil(m1.rows / 65535), 1]);
  }
  private rms(xBuf: GPUBuffer, wBuf: GPUBuffer, oBuf: GPUBuffer, n: number): void {
    this.op('RMS', this.P.rms, [this.uniform([n, { f: this.cfg.rmsEps }, 0, 0]), xBuf, wBuf, oBuf], [1, 1, 1]);
  }

  private buildPlan(model: SilModel): void {
    const { cfg, b } = this;
    this.ops = [];
    this.layerStart = [];
    const siluMode = (cfg.flags & FLAG.SILU) ? 1 : 0;
    const qknorm = (cfg.flags & FLAG.QKNORM) ? 1 : 0;
    const ropeThreads = cfg.nHeads + cfg.nKvHeads + cfg.kvDim;

    for (let l = 0; l < this.nLayers; l++) {
      this.curLayer = l;
      this.trackTarget = this.layerOwnedBuffers[l];
      this.layerStart.push(this.ops.length);
      const W = this.W.layers[l], M = model.layers[l], layerOff = l * cfg.maxSeq * cfg.kvDim;
      const vres = (cfg.flags & FLAG.VRES) ? (l === 0 ? 1 : 2) : 0;

      // 1. Attention Pre-Norm
      this.rms(b.x, W.rmsAtt, b.xn, cfg.dModel);
      // 2. Fused Wq + Wk + Wv GEMV (3 -> 1 dispatch)
      this.gemvQkv(M.wq, W.wqkv, b.xn, b.q, b.k, b.v);
      // 3. Fused RoPE + QKNorm + Value-Residual + KV Cache Store (2 -> 1 dispatch)
      this.op('RoPE', this.P.ropeKv, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, qknorm, { f: cfg.rmsEps }, cfg.maxSeq, layerOff, vres]),
        this.dyn, b.q, b.k, b.v, b.v0, b.rcos, b.rsin, b.kc, b.vc,
      ], [Math.ceil(ropeThreads / 64), 1, 1]);
      // 4. Multi-Head / GQA Causal Attention
      this.op('Attn', this.P.att, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, cfg.maxSeq, layerOff, { f: 1 / Math.fround(Math.sqrt(cfg.headDim)) }, 0, 0]),
        this.dyn, b.q, b.kc, b.vc, b.att, b.ao,
      ], [cfg.nHeads, 1, 1]);
      let woIn = b.ao;
      if (cfg.subln) { this.rms(b.ao, W.rmsSubAtt!, b.ao2, cfg.qDim); woIn = b.ao2; }
      // 5. Fused Wo + Residual Accumulate into `b.x` (2 -> 1 dispatch)
      this.gemv('Wo', M.wo, W.wo, woIn, b.x, true);

      // 6. FFN Pre-Norm
      this.rms(b.x, W.rmsFfn, b.xn, cfg.dModel);
      // 7. Fused W1 + W3 + GLU with GPU ReLU^2 W3 Zero-Skipping (3 -> 1 dispatch)
      this.gemvFfnGlu(M.w1, W.w1, W.w3, b.xn, b.h1, siluMode);
      let w2In = b.h1;
      if (cfg.subln) { this.rms(b.h1, W.rmsSubFfn!, b.h2, cfg.dFf); w2In = b.h2; }
      // 8. Fused W2 + Residual Accumulate into `b.x` (2 -> 1 dispatch)
      this.gemv('W2', M.w2, W.w2, w2In, b.x, true);
    }
    this.layerOps = this.ops.length;
    this.layerStart.push(this.layerOps);
    this.curLayer = -1;
    this.headLogitsOps = this.layerOps;
    if (this.withHead) {
      this.trackTarget = this.headOwnedBuffers;
      this.rms(b.x, this.W.rmsFinal!, b.xn, cfg.dModel);
      this.gemv('LMH', model.head, this.W.head!, b.xn, b.logits, false);
      this.headLogitsOps = this.ops.length;
      const softcap = (cfg.flags & FLAG.SOFTCAP) ? 1 : 0;
      this.op('Arg', this.P.arg, [
        this.uniform([cfg.vocab, softcap, 0, 0]),
        this.argDyn, b.logits, b.recent, b.argOut,
      ], [1, 1, 1]);
    }
    this.trackTarget = null;
  }

  /** Copy `tokEmb` out of the raw `.sil` ArrayBuffer so all already-uploaded layer weight bytes can be GC'd. */
  detachHostBuffer(sharedTokEmb?: Float32Array): Float32Array {
    if (sharedTokEmb) {
      this.tokEmb = sharedTokEmb;
      return this.tokEmb;
    }
    if (this.tokEmb.byteOffset !== 0 || this.tokEmb.buffer.byteLength !== this.tokEmb.byteLength) {
      this.tokEmb = this.tokEmb.slice();
    }
    return this.tokEmb;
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
  private embed(token: number): Float32Array {
    const c = this.cfg; if (token < 0 || token >= c.vocab) token = 0;
    return this.tokEmb.subarray(token * c.dModel, (token + 1) * c.dModel);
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

    // Save initial hidden state x (+ v0) so multi-pass replay at fixed `pos` is 100% state-idempotent.
    const xBytes = c.dModel * 4, v0Bytes = c.kvDim * 4;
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
        // Restore `b.x` before each bucket replay so residual-accumulating `Wo` / `W2` never blow up to NaN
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

  /** KV migration: copy of the first `n` positions of a layer's K/V cache. */
  async readKv(layer: number, n: number): Promise<{ k: Float32Array; v: Float32Array }> {
    const all = await this.readKvRange(layer, layer + 1, 0, n);
    const len = n * this.cfg.kvDim;
    return { k: all.subarray(0, len), v: all.subarray(len, len * 2) };
  }
  /**
   * Batched KV migration: read `[startPos, startPos + count)` K and V rows for every layer in `[l0, l1)`
   * using a single command encoder and a single `mapAsync` round-trip.
   */
  async readKvRange(l0: number, l1: number, startPos: number, count: number): Promise<Float32Array> {
    const nL = Math.max(0, l1 - l0);
    if (nL === 0 || count <= 0) return new Float32Array(0);
    const c = this.cfg;
    const sliceBytes = count * c.kvDim * 4;
    const layerStrideBytes = c.maxSeq * c.kvDim * 4;
    const posOffBytes = startPos * c.kvDim * 4;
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
    const all = new Float32Array(stage.getMappedRange(0, totalBytes).slice(0));
    stage.unmap();
    stage.destroy();
    return all;
  }
  writeKv(layer: number, k: Float32Array, v: Float32Array, n: number): void {
    this.writeKvSlice(layer, 0, n, k, v);
  }
  writeKvSlice(layer: number, startPos: number, count: number, k: Float32Array, v: Float32Array): void {
    if (count <= 0) return;
    const c = this.cfg;
    const off = (layer * c.maxSeq + startPos) * c.kvDim * 4;
    const bytes = count * c.kvDim * 4;
    this.device.queue.writeBuffer(this.b.kc, off, k.buffer as ArrayBuffer, k.byteOffset, bytes);
    this.device.queue.writeBuffer(this.b.vc, off, v.buffer as ArrayBuffer, v.byteOffset, bytes);
  }

  private ensurePipeBuffers(minCap: number, needReadback: boolean): void {
    const havePipe = this.pipeCap >= minCap && this.pipeXIn && this.pipeDynIn && (!needReadback || (this.pipeOut[0] && this.pipeOut[1]));
    if (havePipe) return;
    const cap = Math.max(16, minCap);
    const c = this.cfg;
    const vres = !!(c.flags & FLAG.VRES);
    const strideFloats = c.dModel + (vres ? c.kvDim : 0);
    const outBytes = Math.max(16, cap * strideFloats * 4);
    for (const old of [this.pipeXIn, this.pipeDynIn, this.pipeOut[0], this.pipeOut[1]]) {
      if (old) this.freeBuffer(old);
    }
    this.pipeOut = [null, null];
    const mk = (size: number, usage: number, label: string): GPUBuffer => {
      const actual = Math.max(16, size);
      const b = this.device.createBuffer({ size: actual, usage, label });
      this.allocatedBuffers.push(b);
      this.bufferSizes.set(b, actual);
      this.gpuBytes += actual;
      return b;
    };
    this.pipeXIn = mk(cap * c.dModel * 4, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'pipe_xin');
    this.pipeDynIn = mk(cap * 16, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, 'pipe_dyn');
    if (needReadback) {
      this.pipeOut = [
        mk(outBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'pipe_out0'),
        mk(outBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'pipe_out1'),
      ];
    }
    this.pipeXScratch = new Float32Array(cap * c.dModel);
    this.pipeDynScratch = new Uint32Array(cap * 4);
    this.pipeCap = cap;
  }

  /**
   * Submit a micro-batch of `count` prefill tokens across GPU layers `[0, l1)` in a single command
   * buffer and immediately initiate `mapAsync` on double-buffered `pipeOut[slot]` without waiting.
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
    this.ensurePipeBuffers(count, true);
    const xScratch = this.pipeXScratch!;
    const dynScratch = this.pipeDynScratch!;
    for (let i = 0; i < count; i++) {
      xScratch.set(this.embed(tokens[tokOffset + i]), i * c.dModel);
      const p = Math.min(Math.max(startPos + i, 0), c.maxSeq - 1);
      dynScratch[i * 4] = p;
      dynScratch[i * 4 + 1] = 0;
      dynScratch[i * 4 + 2] = 0;
      dynScratch[i * 4 + 3] = 0;
    }
    const q = this.device.queue;
    q.writeBuffer(this.pipeXIn!, 0, xScratch.buffer as ArrayBuffer, 0, count * c.dModel * 4);
    q.writeBuffer(this.pipeDynIn!, 0, dynScratch.buffer as ArrayBuffer, 0, count * 16);

    const stage = this.pipeOut[slot]!;
    const xBytes = c.dModel * 4;
    const v0Bytes = c.kvDim * 4;
    const strideBytes = xBytes + (vres ? v0Bytes : 0);
    const upTo = this.layerStart[l1];
    const enc = this.device.createCommandEncoder();
    for (let i = 0; i < count; i++) {
      enc.copyBufferToBuffer(this.pipeXIn!, i * xBytes, this.b.x, 0, xBytes);
      enc.copyBufferToBuffer(this.pipeDynIn!, i * 16, this.dyn, 0, 16);
      const pass = enc.beginComputePass();
      for (let opIdx = 0; opIdx < upTo; opIdx++) {
        const op = this.ops[opIdx];
        pass.setPipeline(op.pipeline);
        pass.setBindGroup(0, op.bind);
        pass.dispatchWorkgroups(...op.groups);
      }
      pass.end();
      const dstBase = i * strideBytes;
      enc.copyBufferToBuffer(this.b.x, 0, stage, dstBase, xBytes);
      if (vres) enc.copyBufferToBuffer(this.b.v0, 0, stage, dstBase + xBytes, v0Bytes);
    }
    q.submit([enc.finish()]);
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

  /** Lazily initialize GPU-resident `tokEmb` + uniform staging for multi-token GPU decode bursts (`tokEmb <= 32 MiB`). */
  private ensureBurstResources(): boolean {
    if (!this.withHead || this.nLayers !== this.cfg.nLayers) return false;
    if (this.burstEmbedBind) return true;
    if (this.tokEmb.byteLength > MAX_GPU_EMB_BYTES) return false;
    const c = this.cfg;
    this.trackTarget = null;
    this.burstEmb = this.upload(this.tokEmb, 'burst_emb');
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

    const stepParams = this.uniform([c.dModel, c.vocab, 0, 0]);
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
   * inside one command encoder (eliminating `steps - 1` `mapAsync` round-trips when `tokEmb <= 32 MiB`).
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

  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    const n = tokens.length;
    if (n === 0) return;
    if (start + n > this.cfg.maxSeq) throw new Error('webgpu: prefill beyond max_seq_len');
    const c = this.cfg;
    const xBytes = c.dModel * 4;
    // Coalesce prefill tokens into single-submit command buffers of up to 32 tokens (eliminates N-1 queue.submit IPCs)
    const CHUNK = 32;
    this.ensurePipeBuffers(Math.min(n, CHUNK), false);
    const xScratch = this.pipeXScratch!;
    const dynScratch = this.pipeDynScratch!;
    const q = this.device.queue;

    for (let off = 0; off < n; off += CHUNK) {
      const cnt = Math.min(CHUNK, n - off);
      for (let i = 0; i < cnt; i++) {
        xScratch.set(this.embed(tokens[off + i]), i * c.dModel);
        dynScratch[i * 4] = Math.min(Math.max(start + off + i, 0), c.maxSeq - 1);
        dynScratch[i * 4 + 1] = 0;
        dynScratch[i * 4 + 2] = 0;
        dynScratch[i * 4 + 3] = 0;
      }
      q.writeBuffer(this.pipeXIn!, 0, xScratch.buffer as ArrayBuffer, 0, cnt * xBytes);
      q.writeBuffer(this.pipeDynIn!, 0, dynScratch.buffer as ArrayBuffer, 0, cnt * 16);

      const enc = this.device.createCommandEncoder();
      for (let i = 0; i < cnt; i++) {
        enc.copyBufferToBuffer(this.pipeXIn!, i * xBytes, this.b.x, 0, xBytes);
        enc.copyBufferToBuffer(this.pipeDynIn!, i * 16, this.dyn, 0, 16);
        const pass = enc.beginComputePass();
        for (let opIdx = 0; opIdx < this.layerOps; opIdx++) {
          const op = this.ops[opIdx];
          pass.setPipeline(op.pipeline);
          pass.setBindGroup(0, op.bind);
          pass.dispatchWorkgroups(...op.groups);
        }
        pass.end();
      }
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
