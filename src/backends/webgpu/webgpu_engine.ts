// WebGPU engine: runs transformer layers [0, nLayers) (and optionally the lm_head)
// as WGSL compute dispatches. Embedding gather happens on the host (token_emb never
// leaves system memory). FP32 KV cache.
import { parseSil, ropeTables, softcapAndArgmax, FLAG, QUANT, type SilConfig, type SilMatrix, type SilModel } from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type ProfileResult } from '../web_backend.js';
import { awaitGpu } from './webgpu_device.js';

const USAGE_STORAGE = 0x80 | 0x08 | 0x04; // STORAGE | COPY_DST | COPY_SRC
const USAGE_UNIFORM = 0x40 | 0x08;        // UNIFORM | COPY_DST

type Word = number | { f: number };
interface MatBufs { w?: GPUBuffer; qs?: GPUBuffer; sc?: GPUBuffer }
interface LayerBufs {
  rmsAtt: GPUBuffer; rmsFfn: GPUBuffer; rmsSubAtt?: GPUBuffer; rmsSubFfn?: GPUBuffer;
  wq: MatBufs; wk: MatBufs; wv: MatBufs; wo: MatBufs; w1: MatBufs; w3: MatBufs; w2: MatBufs;
}
interface Op { pipeline: GPUComputePipeline; bind: GPUBindGroup; groups: [number, number, number]; kind: string; layer: number }
interface ReadSpec { src: GPUBuffer; dstOffset: number; bytes: number }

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

export class WebGpuEngine implements Engine {
  name = 'webgpu';
  gpuBytes = 0;
  device!: GPUDevice;
  cfg!: SilConfig;
  tokEmb!: Float32Array;
  nLayers = 0;
  withHead = false;
  layerOps = 0;
  private b!: Record<string, GPUBuffer>;
  private W!: { layers: LayerBufs[]; rmsFinal?: GPUBuffer; head?: MatBufs };
  private P!: Record<string, GPUComputePipeline>;
  private kernels: Record<string, string> = {};
  private ops: Op[] = [];
  private curLayer = -1;
  /** op index where each layer starts (+ one past the last layer); the lm_head ops follow */
  private layerStart: number[] = [];
  private allocatedBuffers: GPUBuffer[] = [];
  private bufferSizes = new Map<GPUBuffer, number>();
  private layerOwnedBuffers: GPUBuffer[][] = [];
  private headOwnedBuffers: GPUBuffer[] = [];
  private trackTarget: GPUBuffer[] | null = null;
  private dyn!: GPUBuffer;
  private readback!: GPUBuffer;
  private pipeCap = 0;
  private pipeXIn: GPUBuffer | null = null;
  private pipeDynIn: GPUBuffer | null = null;
  private pipeOut: [GPUBuffer | null, GPUBuffer | null] = [null, null];
  private pipeXScratch: Float32Array | null = null;
  private pipeDynScratch: Uint32Array | null = null;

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
  private freeBuffer(b: GPUBuffer | undefined): void {
    if (!b) return;
    const sz = this.bufferSizes.get(b);
    if (sz !== undefined) {
      this.bufferSizes.delete(b);
      this.gpuBytes = Math.max(0, this.gpuBytes - sz);
    }
    try { b.destroy(); } catch { /* ignore */ }
  }
  private upload(typed: ArrayBufferView, label = 'w'): GPUBuffer {
    const b = this.buf(typed.byteLength, USAGE_STORAGE, label);
    this.device.queue.writeBuffer(b, 0, typed.buffer as ArrayBuffer, typed.byteOffset, typed.byteLength);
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

  private async buildBuffers(model: SilModel): Promise<void> {
    const { cfg } = this;
    const nL = this.nLayers;
    this.trackTarget = null;
    const b: Record<string, GPUBuffer> = {
      x: this.buf(cfg.dModel * 4, USAGE_STORAGE, 'x'),
      xn: this.buf(cfg.dModel * 4, USAGE_STORAGE, 'xn'),
      q: this.buf(cfg.qDim * 4), k: this.buf(cfg.kvDim * 4), v: this.buf(cfg.kvDim * 4), v0: this.buf(cfg.kvDim * 4),
      att: this.buf(cfg.nHeads * cfg.maxSeq * 4), ao: this.buf(cfg.qDim * 4), ao2: this.buf(cfg.qDim * 4),
      o: this.buf(cfg.dModel * 4), h1: this.buf(cfg.dFf * 4), h2: this.buf(cfg.dFf * 4),
      kc: this.buf(Math.max(1, nL) * cfg.maxSeq * cfg.kvDim * 4, USAGE_STORAGE, 'kcache'),
      vc: this.buf(Math.max(1, nL) * cfg.maxSeq * cfg.kvDim * 4, USAGE_STORAGE, 'vcache'),
    };
    this.b = b;
    const maxRead = Math.max(cfg.dModel + cfg.kvDim, this.withHead ? cfg.vocab : 0);
    const rbSize = Math.max(16, maxRead * 4);
    this.readback = this.device.createBuffer({ size: rbSize, usage: 0x01 | 0x08, label: 'readback' }); // MAP_READ | COPY_DST
    this.allocatedBuffers.push(this.readback);
    this.bufferSizes.set(this.readback, rbSize);
    this.dyn = this.buf(16, USAGE_UNIFORM, 'dyn');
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
        wq: wbuf(L.wq), wk: wbuf(L.wk), wv: wbuf(L.wv), wo: wbuf(L.wo), w1: wbuf(L.w1), w3: wbuf(L.w3), w2: wbuf(L.w2),
      };
      if (cfg.subln) { o.rmsSubAtt = this.upload(L.rmsSubAtt!); o.rmsSubFfn = this.upload(L.rmsSubFfn!); }
      this.W.layers.push(o);
      if (inBrowserMain && nL > 6 && (l & 3) === 3) await new Promise((r) => setTimeout(r, 0));
    }
    if (this.withHead) {
      this.trackTarget = this.headOwnedBuffers;
      b.logits = this.buf(cfg.vocab * 4, USAGE_STORAGE, 'logits');
      this.W.rmsFinal = this.upload(model.rmsFinal);
      this.W.head = wbuf(model.head);
    }
    this.trackTarget = null;
  }

  private async buildPipelines(): Promise<void> {
    const dev = this.device;
    const mk = (code: string, label: string): Promise<GPUComputePipeline> =>
      dev.createComputePipelineAsync({ layout: 'auto', compute: { module: dev.createShaderModule({ code, label }), entryPoint: 'main' } });
    const K = this.kernels;
    const [gf, gq, gt, rms, rope, kv, att, glu, add] = await Promise.all([
      mk(K.GEMV_FP32, 'gemv_fp32'), mk(K.GEMV_Q4, 'gemv_q4'), mk(K.GEMV_T158, 'gemv_t158'),
      mk(K.RMSNORM, 'rmsnorm'), mk(K.ROPE_QK, 'rope_qk'), mk(K.KV_STORE, 'kv_store'),
      mk(K.ATTENTION, 'attention'), mk(K.GLU, 'glu'), mk(K.ADD, 'add'),
    ]);
    this.P = { [QUANT.FP32]: gf, [QUANT.Q4_0]: gq, [QUANT.T158]: gt, rms, rope, kv, att, glu, add };
  }

  private op(kind: string, pipeline: GPUComputePipeline, entries: GPUBuffer[], groups: [number, number, number]): void {
    const bind = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    this.ops.push({ pipeline, bind, groups, kind, layer: this.curLayer });
  }
  private gemv(kind: string, m: SilMatrix, wb: MatBufs, xBuf: GPUBuffer, yBuf: GPUBuffer): void {
    const u = this.uniform([m.rows, m.cols, m.pcols, 0]);
    const entries = m.qt === QUANT.FP32 ? [u, xBuf, wb.w!, yBuf] : [u, xBuf, wb.qs!, wb.sc!, yBuf];
    this.op(kind, this.P[m.qt], entries, [Math.min(m.rows, 65535), Math.ceil(m.rows / 65535), 1]);
  }
  private rms(xBuf: GPUBuffer, wBuf: GPUBuffer, oBuf: GPUBuffer, n: number): void {
    this.op('RMS', this.P.rms, [this.uniform([n, { f: this.cfg.rmsEps }, 0, 0]), xBuf, wBuf, oBuf], [1, 1, 1]);
  }
  private add(kind: string, n: number, xBuf: GPUBuffer, dBuf: GPUBuffer): void {
    this.op(kind, this.P.add, [this.uniform([n]), xBuf, dBuf], [Math.ceil(n / 64), 1, 1]);
  }

  private buildPlan(model: SilModel): void {
    const { cfg, b } = this;
    this.ops = [];
    this.layerStart = [];
    for (let l = 0; l < this.nLayers; l++) {
      this.curLayer = l;
      this.trackTarget = this.layerOwnedBuffers[l];
      this.layerStart.push(this.ops.length);
      const W = this.W.layers[l], M = model.layers[l], layerOff = l * cfg.maxSeq * cfg.kvDim;
      this.rms(b.x, W.rmsAtt, b.xn, cfg.dModel);
      this.gemv('Wqkv', M.wq, W.wq, b.xn, b.q);
      this.gemv('Wqkv', M.wk, W.wk, b.xn, b.k);
      this.gemv('Wqkv', M.wv, W.wv, b.xn, b.v);
      this.op('RoPE', this.P.rope, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, (cfg.flags & FLAG.QKNORM) ? 1 : 0, { f: cfg.rmsEps }, 0, 0, 0]),
        this.dyn, b.q, b.k, b.rcos, b.rsin], [Math.ceil((cfg.nHeads + cfg.nKvHeads) / 64), 1, 1]);
      const vres = (cfg.flags & FLAG.VRES) ? (l === 0 ? 1 : 2) : 0;
      this.op('RoPE', this.P.kv, [this.uniform([cfg.kvDim, cfg.maxSeq, layerOff, vres]), this.dyn, b.k, b.v, b.v0, b.kc, b.vc],
        [Math.ceil(cfg.kvDim / 64), 1, 1]);
      this.op('Attn', this.P.att, [
        this.uniform([cfg.nHeads, cfg.nKvHeads, cfg.headDim, cfg.maxSeq, layerOff, { f: 1 / Math.fround(Math.sqrt(cfg.headDim)) }, 0, 0]),
        this.dyn, b.q, b.kc, b.vc, b.att, b.ao], [cfg.nHeads, 1, 1]);
      let woIn = b.ao;
      if (cfg.subln) { this.rms(b.ao, W.rmsSubAtt!, b.ao2, cfg.qDim); woIn = b.ao2; }
      this.gemv('Wo', M.wo, W.wo, woIn, b.o);
      this.add('Wo', cfg.dModel, b.x, b.o);

      this.rms(b.x, W.rmsFfn, b.xn, cfg.dModel);
      this.gemv('FFN', M.w1, W.w1, b.xn, b.h1);
      this.gemv('FFN', M.w3, W.w3, b.xn, b.h2);
      this.op('FFN', this.P.glu, [this.uniform([cfg.dFf, (cfg.flags & FLAG.SILU) ? 1 : 0, 0, 0]), b.h1, b.h2], [Math.ceil(cfg.dFf / 64), 1, 1]);
      let w2In = b.h1;
      if (cfg.subln) { this.rms(b.h1, W.rmsSubFfn!, b.h2, cfg.dFf); w2In = b.h2; }
      this.gemv('W2', M.w2, W.w2, w2In, b.o);
      this.add('W2', cfg.dModel, b.x, b.o);
    }
    this.layerOps = this.ops.length;
    this.layerStart.push(this.layerOps);
    this.curLayer = -1;
    if (this.withHead) {
      this.trackTarget = this.headOwnedBuffers;
      this.rms(b.x, this.W.rmsFinal!, b.xn, cfg.dModel);
      this.gemv('LMH', model.head, this.W.head!, b.xn, b.logits);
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

  /** Destroy GPU weight/uniform buffers for layers `[keepLayers, nLayers)` (and optional `lm_head`). */
  trimLayers(keepLayers: number, keepHead: boolean): void {
    const targetL = Math.max(0, Math.min(this.nLayers, keepLayers));
    if (targetL === 0 && !keepHead) {
      this.destroy();
      this.nLayers = 0;
      this.withHead = false;
      this.layerOps = 0;
      return;
    }
    for (let l = targetL; l < this.nLayers; l++) {
      for (const b of this.layerOwnedBuffers[l]) this.freeBuffer(b);
    }
    this.layerOwnedBuffers.length = targetL;
    this.W.layers.length = targetL;

    const allowHead = keepHead && targetL === this.cfg.nLayers;
    if (!allowHead && this.withHead) {
      for (const b of this.headOwnedBuffers) this.freeBuffer(b);
      this.headOwnedBuffers.length = 0;
      this.W.rmsFinal = undefined;
      this.W.head = undefined;
      delete this.b.logits;
      this.withHead = false;
    }
    if (targetL < this.nLayers) {
      this.nLayers = targetL;
      this.layerOps = this.layerStart[targetL] ?? 0;
      this.layerStart.length = targetL + 1;
    }
    if (!this.withHead) {
      this.ops.length = this.layerOps;
    }
    this.allocatedBuffers = this.allocatedBuffers.filter((b) => this.bufferSizes.has(b));
  }

  /** Warm compute pipelines once without requiring `withHead` (works for partial `[0, s)` engines too). */
  async warm(): Promise<void> {
    if (this.nLayers <= 0 && !this.withHead) return;
    if (this.withHead && this.nLayers === this.cfg.nLayers) {
      await this.forward(0, 0);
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

  private submit(pos: number, from: number, upTo: number, readSpec: ReadSpec[] | null): void {
    const dev = this.device, q = dev.queue;
    q.writeBuffer(this.dyn, 0, new Uint32Array([Math.min(Math.max(pos, 0), this.cfg.maxSeq - 1), 0, 0, 0]));
    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = from; i < upTo; i++) {
      const op = this.ops[i];
      pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups);
    }
    pass.end();
    if (readSpec) for (const r of readSpec) enc.copyBufferToBuffer(r.src, 0, this.readback, r.dstOffset, r.bytes);
    q.submit([enc.finish()]);
  }
  private async read(bytes: number): Promise<Float32Array> {
    await awaitGpu(this.device, this.readback.mapAsync(GPUMapMode.READ, 0, bytes));
    const out = new Float32Array(this.readback.getMappedRange(0, bytes).slice(0));
    this.readback.unmap();
    return out;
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
   * Uses GPU `timestamp-query` when available (and `2 * nOps <= 4096`), else submit+wait wall-clock per op.
   */
  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    return this.profileSegment({ x: this.embed(token), pos, l0: 0, l1: this.nLayers, head: this.withHead });
  }

  async profileSegment(o: { x: Float32Array; pos: number; l0: number; l1: number; head: boolean }): Promise<ProfileResult> {
    const dev = this.device, c = this.cfg;
    const vres = !!(c.flags & FLAG.VRES);
    const from = this.layerStart[o.l0], to = o.head ? this.ops.length : this.layerStart[o.l1];
    const slice = this.ops.slice(from, to), n = slice.length;
    const nL = Math.max(0, o.l1 - o.l0);
    const approxWeights = nL * (2 * c.dModel * c.qDim + 2 * c.dModel * c.kvDim + 3 * c.dModel * c.dFf) + (o.head ? c.dModel * c.vocab : 0);

    const embReps = Math.max(1, Math.min(64, Math.round(2_000_000 / Math.max(256, c.dModel))));
    const dynWord = new Uint32Array([Math.min(Math.max(o.pos, 0), c.maxSeq - 1), 0, 0, 0]);
    const tEmb0 = performance.now();
    for (let r = 0; r < embReps; r++) {
      this.setX(o.x);
      dev.queue.writeBuffer(this.dyn, 0, dynWord);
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
      if (o.head) enc.copyBufferToBuffer(this.b.logits, 0, this.readback, 0, c.vocab * 4);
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
      // Batched per-bucket wall-clock timing (for browsers without timestamp-query, e.g. iOS Safari):
      // only 8 GPU fence waits total instead of N per-op waits, repeated `reps` times with fence-overhead subtraction.
      const reps = Math.max(1, Math.min(64, Math.round(80_000_000 / Math.max(1, approxWeights))));
      method = `gpu-wallclock(${reps}x)`;

      // 1. Prime intermediate activation buffers with one clean pass
      {
        const encWarm = dev.createCommandEncoder();
        const pass = encWarm.beginComputePass();
        for (const op of slice) { pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups); }
        pass.end();
        dev.queue.submit([encWarm.finish()]);
        await awaitGpu(dev, dev.queue.onSubmittedWorkDone());
      }

      // 2. Measure single-submit empty fence latency baseline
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

      // 3. Time each distinct kernel bucket across `reps` batched replays in one submit
      const byBucket = new Map<string, number[]>();
      slice.forEach((op, idx) => {
        let arr = byBucket.get(op.kind);
        if (!arr) { arr = []; byBucket.set(op.kind, arr); }
        arr.push(idx);
      });
      for (const [, indices] of byBucket) {
        const enc = dev.createCommandEncoder();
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

      // 4. Restore exact post-step state (x, v0, kc[pos], vc[pos], logits) with one clean forward pass
      const encClean = dev.createCommandEncoder();
      encClean.copyBufferToBuffer(xSave, 0, this.b.x, 0, xBytes);
      if (v0Save) encClean.copyBufferToBuffer(v0Save, 0, this.b.v0, 0, v0Bytes);
      const passClean = encClean.beginComputePass();
      for (const op of slice) { passClean.setPipeline(op.pipeline); passClean.setBindGroup(0, op.bind); passClean.dispatchWorkgroups(...op.groups); }
      passClean.end();
      if (o.head) encClean.copyBufferToBuffer(this.b.logits, 0, this.readback, 0, c.vocab * 4);
      dev.queue.submit([encClean.finish()]);
      await awaitGpu(dev, dev.queue.onSubmittedWorkDone());
    } else {
      method = 'gpu-wallclock';
    }
    xSave.destroy();
    v0Save?.destroy();

    let argMs = 0;
    if (o.head) {
      const tRead0 = performance.now();
      const logits = await this.read(c.vocab * 4);
      const readMs = performance.now() - tRead0;
      const argReps = Math.max(1, Math.min(32, Math.round(1_000_000 / Math.max(256, c.vocab))));
      const needCopy = !!(c.flags & FLAG.SOFTCAP) && argReps > 1;
      const tArg0 = performance.now();
      for (let r = 0; r < argReps; r++) {
        softcapAndArgmax(needCopy && r + 1 < argReps ? logits.slice() : logits, c);
      }
      argMs = readMs + (performance.now() - tArg0) / argReps;
    }

    const byKind: Record<string, { ms: number; count: number }> = {};
    for (const k of DECODE_PROF_KEYS) byKind[k] = { ms: 0, count: 0 };
    byKind.Emb = { ms: embMs, count: 1 };
    if (o.head) byKind.Arg = { ms: argMs, count: 1 };

    const perLayer: number[] = new Array(Math.max(0, o.l1 - o.l0)).fill(0);
    let gpuTotal = 0;
    slice.forEach((op, i) => {
      const k = (byKind[op.kind] ??= { ms: 0, count: 0 });
      k.ms += ms[i]; k.count++; gpuTotal += ms[i];
      if (op.layer >= o.l0 && op.layer < o.l1) perLayer[op.layer - o.l0] += ms[i];
    });
    const total = embMs + gpuTotal + argMs;
    return { method, byKind, perLayer, totalMs: total, gpuMs: gpuTotal, cpuMs: embMs + argMs };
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
   * `read` returns the new hidden state (+V0) or, with `head`, the logits; `wait` blocks until the GPU is
   * done even when nothing is read back (needed for honest timing).
   */
  async runSegment(o: { x: Float32Array; pos: number; l0: number; l1: number; head: boolean; read: boolean; wait?: boolean }):
      Promise<{ x?: Float32Array; v0?: Float32Array | null; logits?: Float32Array }> {
    const c = this.cfg, vres = !!(c.flags & FLAG.VRES);
    if (o.head && (!this.withHead || o.l1 !== this.nLayers)) throw new Error('webgpu: head requires the full layer range and an engine built with lm_head');
    this.setX(o.x);
    const from = this.layerStart[o.l0], to = o.head ? this.ops.length : this.layerStart[o.l1];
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
   * Packed layout per layer `l` (`0 .. l1-l0-1`): `K[l]` (`count * kvDim` floats), then `V[l]` (`count * kvDim` floats).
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

  private ensurePipeBuffers(minCap: number): void {
    if (this.pipeCap >= minCap && this.pipeXIn && this.pipeDynIn && this.pipeOut[0] && this.pipeOut[1]) return;
    const cap = Math.max(16, minCap);
    const c = this.cfg;
    const vres = !!(c.flags & FLAG.VRES);
    const strideFloats = c.dModel + (vres ? c.kvDim : 0);
    const outBytes = Math.max(16, cap * strideFloats * 4);
    for (const old of [this.pipeXIn, this.pipeDynIn, this.pipeOut[0], this.pipeOut[1]]) {
      if (old) this.freeBuffer(old);
    }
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
    this.pipeOut = [
      mk(outBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'pipe_out0'),
      mk(outBytes, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, 'pipe_out1'),
    ];
    this.pipeXScratch = new Float32Array(cap * c.dModel);
    this.pipeDynScratch = new Uint32Array(cap * 4);
    this.pipeCap = cap;
  }

  /**
   * Submit a micro-batch of `count` prefill tokens across GPU layers `[0, l1)` in a single command
   * buffer and immediately initiate `mapAsync` on double-buffered `pipeOut[slot]` without waiting,
   * allowing the host CPU to execute WASM layers `[l1, N)` on the prior micro-batch concurrently.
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
    this.ensurePipeBuffers(count);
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

  async forward(token: number, pos: number): Promise<ForwardResult> {
    if (!this.withHead) throw new Error('webgpu: engine built without lm_head');
    this.setX(this.embed(token));
    this.submit(pos, 0, this.ops.length, [{ src: this.b.logits, dstOffset: 0, bytes: this.cfg.vocab * 4 }]);
    const logits = await this.read(this.cfg.vocab * 4);
    return { token: softcapAndArgmax(logits, this.cfg), logits };
  }

  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    if (start + tokens.length > this.cfg.maxSeq) throw new Error('webgpu: prefill beyond max_seq_len');
    for (let i = 0; i < tokens.length; i++) { this.setX(this.embed(tokens[i])); this.submit(start + i, 0, this.layerOps, null); }
    await awaitGpu(this.device, this.device.queue.onSubmittedWorkDone());
  }
}

/** Split kernels/webgpu_infer.wgsl into its `// @kernel NAME` sections. */
export function parseKernels(src: string): Record<string, string> {
  const out: Record<string, string> = {};
  const parts = src.split(/^\/\/ @kernel (\w+)\s*$/m);
  for (let i = 1; i < parts.length; i += 2) out[parts[i]] = parts[i + 1];
  return out;
}
