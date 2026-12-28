// WebGPU engine: vectorized 4-row decode GEMV, fused SwiGLU / ReLU^2 FFN, Online FlashDecoding,
// universal WGSL KV-FP16, B<=16 batched prefill GEMM, and SilByteSource layer-by-layer streaming.
import {
  parseSil, parseSilHeadSlice, parseSilLayerSlice, readSilConfig, silLayout,
  isSilByteSource, TokenEmbedTable, FLAG,
  type SilByteSource, type SilConfig, type SilInput, type SilMatrix, type SilModel,
} from '../../core/web_silicon_format.js';
import type { Engine, ForwardResult, ProfileResult } from '../web_backend.js';
import { awaitGpu } from './webgpu_device.js';
import {
  AUTO_KV_FP16_BYTES, MAX_RECENT_PENALTY, PREFILL_BATCH,
  padDim, parseKernels,
  type LayerBufs, type MatBufs, type Op, type ReadSpec, type WebGpuOptions,
} from './webgpu_wgsl.js';
import {
  getWebGpuPipelines, gpuAllocCoreScratch, gpuFreeBuf,
  gpuUploadHeadBufs, gpuUploadLayerBufs, type GpuMem,
} from './webgpu_weights.js';
import { buildWebGpuPlan, submitWebGpuPrefillChunk, type PrefillChunkHost } from './webgpu_plan.js';
import {
  initWebGpuBurstBuffers, profileWebGpuSegment, readWebGpuKvRange, runWebGpuBurst, writeWebGpuKvSlice,
  type BurstBuffers,
} from './webgpu_kv.js';

export { parseKernels, type WebGpuOptions };

export class WebGpuEngine implements Engine {
  name = 'webgpu';
  device!: GPUDevice;
  cfg!: SilConfig;
  embTable!: TokenEmbedTable;
  nLayers = 0;
  withHead = false;
  layerOps = 0;
  headLogitsOps = 0;
  useSubgroups = false;
  useKvFp16 = false;
  private mem!: GpuMem;
  private b!: Record<string, GPUBuffer>;
  private W!: { layers: LayerBufs[]; rmsFinal?: GPUBuffer; head?: MatBufs };
  private P!: Record<string, GPUComputePipeline>;
  private kernels: Record<string, string> = {};
  private ops: Op[] = [];
  private batchOps: Op[] = [];
  private batchLayerStart: number[] = [];
  private layerStart: number[] = [];
  private layerOwnedBuffers: GPUBuffer[][] = [];
  private headOwnedBuffers: GPUBuffer[] = [];
  private dyn!: GPUBuffer;
  private dynScratch = new Uint32Array(4);
  private batchDyn!: GPUBuffer;
  private batchDynScratch = new Uint32Array(4);
  private argDyn!: GPUBuffer;
  private argDynScratch = new Uint32Array(4);
  private argDynDirty = false;
  private readback!: GPUBuffer;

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
  private pipeState: PrefillChunkHost | null = null;

  private burstBufs: BurstBuffers | null = null;
  private recentDedup = new Uint32Array(MAX_RECENT_PENALTY);

  get gpuBytes(): number { return this.mem?.gpuBytes ?? 0; }
  get tokEmbBytes(): number { return this.embTable.byteLength; }

  static async create(device: GPUDevice, sil: SilInput | SilModel, opts: WebGpuOptions = {}): Promise<WebGpuEngine> {
    const self = new WebGpuEngine();
    self.device = device;
    if (!opts.kernels) throw new Error('webgpu: kernel source missing (pass the contents of kernels/webgpu_infer.wgsl)');
    self.kernels = parseKernels(opts.kernels);
    const devMaxBind = device.limits?.maxStorageBufferBindingSize ?? 134217728;
    const maxBindingBytes = Math.max(2048, Math.floor((opts.maxBindingBytes ?? devMaxBind) / 256) * 256);
    self.mem = { device, gpuBytes: 0, maxBindingBytes, allocatedBuffers: [], bufferSizes: new Map(), trackTarget: null };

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
    if (opts.kvFp16 === true) self.useKvFp16 = (cfg.headDim & 1) === 0;
    else if (opts.kvFp16 === false) self.useKvFp16 = false;
    else self.useKvFp16 = (cfg.headDim & 1) === 0 && (2 * fp32KvSingle >= AUTO_KV_FP16_BYTES || fp32KvSingle > maxBindingBytes);
    const kvCacheBytesEach = self.useKvFp16 ? Math.ceil(fp32KvSingle / 2) : fp32KvSingle;
    if (kvCacheBytesEach > maxBindingBytes) {
      throw new Error(`webgpu: KV cache (${(kvCacheBytesEach / 1048576).toFixed(1)} MiB) exceeds maxStorageBufferBindingSize (${(maxBindingBytes / 1048576).toFixed(1)} MiB)`);
    }

    if (opts.tokEmb instanceof TokenEmbedTable) self.embTable = opts.tokEmb;
    else if (opts.tokEmb instanceof Float32Array) self.embTable = new TokenEmbedTable(cfg.vocab, cfg.dModel, opts.tokEmb);
    else if (parsedModel) self.embTable = new TokenEmbedTable(cfg.vocab, cfg.dModel, parsedModel.tokEmb);
    else self.embTable = await TokenEmbedTable.fromSource(sil as SilByteSource, cfg);

    const pipePromise = getWebGpuPipelines(device, self.kernels, opts.kernels, self.useKvFp16);
    if (parsedModel) await self.buildBuffersFromModel(parsedModel);
    else await self.buildBuffersFromSource(sil as SilByteSource);
    const pipeRes = await pipePromise;
    self.P = pipeRes.P;
    self.useSubgroups = pipeRes.useSubgroups;

    const plan = buildWebGpuPlan({
      mem: self.mem, cfg, nLayers: self.nLayers, withHead: self.withHead, useKvFp16: self.useKvFp16,
      b: self.b, W: self.W, P: self.P, dyn: self.dyn, batchDyn: self.batchDyn, argDyn: self.argDyn,
      layerOwnedBuffers: self.layerOwnedBuffers, headOwnedBuffers: self.headOwnedBuffers,
      xStride: self.xStride, qStride: self.qStride, kvStride: self.kvStride, ffStride: self.ffStride,
      batchX: self.batchX, batchXn: self.batchXn, batchQ: self.batchQ, batchK: self.batchK, batchV: self.batchV,
      batchV0: self.batchV0, batchAo: self.batchAo, batchAo2: self.batchAo2, batchH1: self.batchH1, batchH2: self.batchH2,
    });
    self.ops = plan.ops;
    self.batchOps = plan.batchOps;
    self.layerStart = plan.layerStart;
    self.batchLayerStart = plan.batchLayerStart;
    self.layerOps = plan.layerOps;
    self.headLogitsOps = plan.headLogitsOps;

    if (opts.detachHostBuffer) self.detachHostBuffer();
    if (self.useKvFp16) self.name = 'webgpu(kv-fp16)';
    return self;
  }

  private allocCoreScratchBuffers(): void {
    const s = gpuAllocCoreScratch(
      this.mem, this.cfg, this.nLayers, this.withHead, this.useKvFp16,
      this.xStride, this.qStride, this.kvStride, this.ffStride, this.argDynScratch,
    );
    this.b = s.b; this.batchX = s.batchX; this.batchXn = s.batchXn; this.batchQ = s.batchQ;
    this.batchK = s.batchK; this.batchV = s.batchV; this.batchV0 = s.batchV0; this.batchAo = s.batchAo;
    this.batchAo2 = s.batchAo2; this.batchH1 = s.batchH1; this.batchH2 = s.batchH2;
    this.batchXHostScratch = s.batchXHostScratch; this.readback = s.readback;
    this.dyn = s.dyn; this.batchDyn = s.batchDyn; this.argDyn = s.argDyn;
    this.W = { layers: [] }; this.layerOwnedBuffers = []; this.headOwnedBuffers = [];
  }

  private uploadHeadStruct(rmsFinal: Float32Array, head: SilMatrix): void {
    const h = gpuUploadHeadBufs(this.mem, this.cfg, this.b, rmsFinal, head, this.headOwnedBuffers);
    this.W.rmsFinal = h.rmsFinal;
    this.W.head = h.head;
  }

  private async buildBuffersFromModel(model: SilModel): Promise<void> {
    this.allocCoreScratchBuffers();
    const inBrowserMain = typeof document !== 'undefined';
    for (let l = 0; l < this.nLayers; l++) {
      const owned: GPUBuffer[] = [];
      this.layerOwnedBuffers.push(owned);
      this.W.layers.push(gpuUploadLayerBufs(this.mem, model.layers[l], this.cfg.subln, owned));
      if (inBrowserMain && this.nLayers > 6 && (l & 3) === 3) await new Promise((r) => setTimeout(r, 0));
    }
    if (this.withHead) this.uploadHeadStruct(model.rmsFinal, model.head);
    this.mem.trackTarget = null;
  }

  private async buildBuffersFromSource(src: SilByteSource): Promise<void> {
    this.allocCoreScratchBuffers();
    const layout = silLayout(this.cfg);
    const inBrowserMain = typeof document !== 'undefined';
    for (let l = 0; l < this.nLayers; l++) {
      const layerAb = await src.sliceBytes(layout.layersOffset + l * layout.layerBytes, layout.layerBytes);
      const owned: GPUBuffer[] = [];
      this.layerOwnedBuffers.push(owned);
      this.W.layers.push(gpuUploadLayerBufs(this.mem, parseSilLayerSlice(layerAb, this.cfg), this.cfg.subln, owned));
      if (inBrowserMain && (l & 1) === 1) await new Promise((r) => setTimeout(r, 0));
    }
    if (this.withHead) {
      const headAb = await src.sliceBytes(layout.headOffset, layout.headBytes);
      const parsedHead = parseSilHeadSlice(headAb, this.cfg);
      this.uploadHeadStruct(parsedHead.rmsFinal, parsedHead.head);
    }
    this.mem.trackTarget = null;
  }

  detachHostBuffer(sharedTable?: TokenEmbedTable): TokenEmbedTable {
    if (sharedTable) { this.embTable = sharedTable; return this.embTable; }
    return this.embTable.detach();
  }

  private freeBurstResources(): void {
    if (!this.burstBufs) return;
    const bb = this.burstBufs;
    for (const bf of [bb.burstEmb, bb.burstStepDyn, bb.burstPosStaging, bb.burstArgStaging, bb.burstStepStaging]) {
      gpuFreeBuf(this.mem, bf);
    }
    this.burstBufs = null;
  }

  trimLayers(keepLayers: number, keepHead: boolean): void {
    const targetL = Math.max(0, Math.min(this.nLayers, keepLayers));
    if (targetL === 0 && !keepHead) {
      this.destroy(); this.nLayers = 0; this.withHead = false; this.layerOps = 0; this.headLogitsOps = 0; return;
    }
    for (let l = targetL; l < this.nLayers; l++) for (const b of this.layerOwnedBuffers[l]) gpuFreeBuf(this.mem, b);
    this.layerOwnedBuffers.length = targetL;
    this.W.layers.length = targetL;
    if (!(keepHead && targetL === this.cfg.nLayers) && this.withHead) {
      this.freeBurstResources();
      for (const b of this.headOwnedBuffers) gpuFreeBuf(this.mem, b);
      this.headOwnedBuffers.length = 0;
      this.W.rmsFinal = undefined; this.W.head = undefined;
      delete this.b.logits; delete this.b.recent; delete this.b.argOut;
      this.withHead = false;
    }
    if (targetL < this.nLayers) {
      this.nLayers = targetL;
      this.layerOps = this.layerStart[targetL] ?? 0;
      this.layerStart.length = targetL + 1;
      this.batchOps.length = this.batchLayerStart[targetL] ?? 0;
      this.batchLayerStart.length = targetL + 1;
    }
    if (!this.withHead) { this.headLogitsOps = this.layerOps; this.ops.length = this.layerOps; }
    this.mem.allocatedBuffers = this.mem.allocatedBuffers.filter((b) => this.mem.bufferSizes.has(b));
  }

  async warm(): Promise<void> {
    if (this.nLayers <= 0 && !this.withHead) return;
    if (this.withHead && this.nLayers === this.cfg.nLayers) await this.forwardGreedy(0, 0);
    else if (this.nLayers > 0) await this.runSegment({ x: this.embed(0), pos: 0, l0: 0, l1: this.nLayers, head: false, read: true });
    this.resetKv();
  }

  opCounts(): Record<string, number> {
    const r: Record<string, number> = {};
    for (const o of this.ops) r[o.kind] = (r[o.kind] ?? 0) + 1;
    return r;
  }

  resetKv(): void {
    if (!this.b?.kc || !this.mem.bufferSizes.has(this.b.kc)) return;
    const enc = this.device.createCommandEncoder();
    enc.clearBuffer(this.b.kc); enc.clearBuffer(this.b.vc); enc.clearBuffer(this.b.v0);
    if (this.batchV0 && this.mem.bufferSizes.has(this.batchV0)) enc.clearBuffer(this.batchV0);
    this.device.queue.submit([enc.finish()]);
  }

  destroy(): void {
    this.freeBurstResources();
    for (const b of this.mem.allocatedBuffers) { try { b.destroy(); } catch { /* ignore */ } }
    this.mem.allocatedBuffers.length = 0; this.mem.bufferSizes.clear();
    this.layerOwnedBuffers.length = 0; this.headOwnedBuffers.length = 0;
    this.ops.length = 0; this.batchOps.length = 0; this.mem.gpuBytes = 0;
  }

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
      dv.setUint32(0, outSlot >>> 0, true); dv.setUint32(4, nRec >>> 0, true);
      dv.setFloat32(8, repPenalty, true); dv.setUint32(12, 0, true);
      q.writeBuffer(this.argDyn, 0, this.argDynScratch);
      this.argDynDirty = true;
    } else if (this.argDynDirty || this.argDynScratch[0] !== (outSlot >>> 0)) {
      this.argDynScratch[0] = outSlot >>> 0; this.argDynScratch[1] = 0;
      this.argDynScratch[2] = 0; this.argDynScratch[3] = 0;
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
    if (readSpec) for (const r of readSpec) enc.copyBufferToBuffer(r.src, r.srcOffset ?? 0, this.readback, r.dstOffset, r.bytes);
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
  embed(token: number): Float32Array { return this.embTable.row(token); }

  async runLayers(x: Float32Array, pos: number): Promise<{ x: Float32Array; v0: Float32Array | null }> {
    const c = this.cfg, vres = !!(c.flags & FLAG.VRES);
    this.setX(x);
    const spec: ReadSpec[] = [{ src: this.b.x, dstOffset: 0, bytes: c.dModel * 4 }];
    if (vres) spec.push({ src: this.b.v0, dstOffset: c.dModel * 4, bytes: c.kvDim * 4 });
    this.submit(pos, 0, this.layerOps, spec);
    const out = await this.read((c.dModel + (vres ? c.kvDim : 0)) * 4);
    return { x: out.subarray(0, c.dModel), v0: vres ? out.subarray(c.dModel) : null };
  }

  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    return this.profileSegment({ x: this.embed(token), pos, l0: 0, l1: this.nLayers, head: this.withHead });
  }

  async profileSegment(o: { x: Float32Array; pos: number; l0: number; l1: number; head: boolean }): Promise<ProfileResult> {
    return profileWebGpuSegment({
      device: this.device, cfg: this.cfg, b: this.b, ops: this.ops, layerStart: this.layerStart,
      dyn: this.dyn, dynScratch: this.dynScratch, readback: this.readback,
      xStride: this.xStride, kvStride: this.kvStride,
      setArgDyn: (s) => this.setArgDyn(s), setX: (x) => this.setX(x), readU32: () => this.readU32(),
    }, o);
  }

  async readHidden(): Promise<{ x: Float32Array; v0: Float32Array | null }> {
    const c = this.cfg, vres = !!(c.flags & FLAG.VRES);
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.b.x, 0, this.readback, 0, c.dModel * 4);
    if (vres) enc.copyBufferToBuffer(this.b.v0, 0, this.readback, c.dModel * 4, c.kvDim * 4);
    this.device.queue.submit([enc.finish()]);
    const out = await this.read((c.dModel + (vres ? c.kvDim : 0)) * 4);
    return { x: out.subarray(0, c.dModel), v0: vres ? out.subarray(c.dModel) : null };
  }

  async idle(): Promise<void> { await awaitGpu(this.device, this.device.queue.onSubmittedWorkDone()); }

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

  async readKv(layer: number, n: number): Promise<{ k: Float32Array; v: Float32Array }> {
    const all = await this.readKvRange(layer, layer + 1, 0, n);
    const len = n * this.cfg.kvDim;
    return { k: all.subarray(0, len), v: all.subarray(len, len * 2) };
  }
  async readKvRange(l0: number, l1: number, startPos: number, count: number): Promise<Float32Array> {
    return readWebGpuKvRange(this.device, this.cfg, this.useKvFp16, this.b.kc, this.b.vc, l0, l1, startPos, count);
  }
  writeKv(layer: number, k: Float32Array, v: Float32Array, n: number): void {
    this.writeKvSlice(layer, 0, n, k, v);
  }
  writeKvSlice(layer: number, startPos: number, count: number, k: Float32Array, v: Float32Array): void {
    writeWebGpuKvSlice(this.device, this.cfg, this.useKvFp16, this.b.kc, this.b.vc, layer, startPos, count, k, v);
  }

  submitPrefillChunk(slot: 0 | 1, tokens: ArrayLike<number>, tokOffset: number, count: number, startPos: number, l1: number):
      { promise: Promise<void>; readAndUnmap: () => Float32Array } {
    this.pipeState ??= {
      mem: this.mem, cfg: this.cfg, embTable: this.embTable, xStride: this.xStride, kvStride: this.kvStride,
      batchX: this.batchX, batchV0: this.batchV0, batchDyn: this.batchDyn, batchDynScratch: this.batchDynScratch,
      batchXHostScratch: this.batchXHostScratch, batchOps: this.batchOps, batchLayerStart: this.batchLayerStart,
      pipeOut: [null, null], pipeCap: 0,
    };
    return submitWebGpuPrefillChunk(this.pipeState, slot, tokens, tokOffset, count, startPos, l1);
  }

  async forwardGreedy(token: number, pos: number, recent?: Uint32Array, repPenalty = 1.0): Promise<number> {
    if (!this.withHead) throw new Error('webgpu: engine built without lm_head');
    this.setX(this.embed(token)); this.setArgDyn(0, recent, repPenalty);
    this.submit(pos, 0, this.ops.length, [{ src: this.b.argOut, dstOffset: 0, bytes: 4 }]);
    return this.readU32();
  }

  async forwardBurst(token: number, startPos: number, steps: number): Promise<Int32Array> {
    if (!this.withHead) throw new Error('webgpu: engine built without lm_head');
    if (steps <= 0) return new Int32Array(0);
    if (steps === 1) return Int32Array.of(await this.forwardGreedy(token, startPos));
    if (!this.burstBufs && this.nLayers === this.cfg.nLayers) {
      this.burstBufs = initWebGpuBurstBuffers(this.mem, this.cfg, this.embTable, this.P.embStep, this.b.argOut, this.b.x);
    }
    if (!this.burstBufs) {
      const out = new Int32Array(steps);
      let tok = token;
      for (let s = 0; s < steps; s++) { tok = await this.forwardGreedy(tok, startPos + s); out[s] = tok; }
      return out;
    }
    const bb = this.burstBufs;
    return runWebGpuBurst({
      device: this.device, cfg: this.cfg, b: this.b, ops: this.ops, dyn: this.dyn,
      argDyn: this.argDyn, readback: this.readback, embStepPipe: this.P.embStep,
      burstEmbedBind: bb.burstEmbedBind, burstStepDyn: bb.burstStepDyn,
      burstPosStaging: bb.burstPosStaging, burstArgStaging: bb.burstArgStaging,
      burstStepStaging: bb.burstStepStaging,
      embed: (t) => this.embed(t), setX: (x) => this.setX(x),
      markArgDynDirty: () => { this.argDynDirty = true; },
    }, token, startPos, steps);
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    if (!this.withHead) throw new Error('webgpu: engine built without lm_head');
    this.setX(this.embed(token)); this.setArgDyn(0);
    const logitBytes = this.cfg.vocab * 4, totalBytes = 16 + logitBytes;
    this.submit(pos, 0, this.ops.length, [
      { src: this.b.argOut, dstOffset: 0, bytes: 4 },
      { src: this.b.logits, dstOffset: 16, bytes: logitBytes },
    ]);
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
    const c = this.cfg, q = this.device.queue;
    if (n === 1) {
      this.setX(this.embed(tokens[0]));
      this.submit(start, 0, this.layerOps, null);
      await awaitGpu(this.device, q.onSubmittedWorkDone());
      return;
    }
    const totalBatchOps = this.batchOps.length, host = this.batchXHostScratch;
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
      const enc = this.device.createCommandEncoder(), pass = enc.beginComputePass();
      for (let opIdx = 0; opIdx < totalBatchOps; opIdx++) {
        const op = this.batchOps[opIdx];
        pass.setPipeline(op.pipeline); pass.setBindGroup(0, op.bind); pass.dispatchWorkgroups(...op.groups);
      }
      pass.end();
      q.submit([enc.finish()]);
    }
    await awaitGpu(this.device, q.onSubmittedWorkDone());
  }
}
