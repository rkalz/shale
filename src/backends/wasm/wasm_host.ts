// WebAssembly CPU engine: thin host around build/web/shale.wasm (and SharedArrayBuffer multi-worker
// build/web/shale_mt.wasm when `wasmMt` is supplied and `threads > 1`).
// Supports direct chunked streaming from `SilByteSource` (>1 GiB models without duplicate JS ArrayBuffers).
import {
  isSilByteSource, parseSil, probeSilHeader, readSilConfig, silLayout,
  type SilConfig, type SilInput,
} from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type ProfileResult } from '../web_backend.js';
import {
  canUseSharedWasmMemory, chooseWasmThreads, computeSharedMemoryPages, detectHardwareConcurrency,
  spawnPoolHelpers, toUnsharedArrayBuffer, type PoolHelpersHandle,
} from './wasm_pool.js';

const MAX_WASM32_LOAD_BYTES = 2048 * 1024 * 1024 - 64 * 1024 * 1024; // ~1.94 GiB safe signed-i32 linear-memory budget

interface WasmExports {
  memory?: WebAssembly.Memory;
  shale_alloc(bytes: number): number;
  shale_heap_mark(): void;
  shale_heap_release(): void;
  shale_load(ptr: number, len: number): number;
  shale_load_slice(ptr: number, len: number, firstLayer: number, lastLayer: number, hasEmb: number, hasHead: number): number;
  shale_create(firstLayer: number): number;
  shale_create_range(firstLayer: number, lastLayer: number): number;
  shale_reset_kv(): void;
  shale_x_ptr(): number;
  shale_kv_ptr(which: number, layer: number): number;
  shale_v0_ptr(): number;
  shale_logits_ptr(): number;
  shale_ffn_sparsity(): number;
  shale_embed(token: number): void;
  shale_layers(pos: number, l0: number, l1: number): number;
  shale_layers_batch(startPos: number, count: number, l0: number, l1: number, packedXv0Ptr: number): number;
  shale_head(): number;
  shale_head_penalized(recentPtr: number, nRecent: number, repPen: number): number;
  shale_forward(token: number, pos: number): number;
  shale_forward_penalized(token: number, pos: number, recentPtr: number, nRecent: number, repPen: number): number;
  shale_forward_burst(firstToken: number, startPos: number, steps: number, outPtr: number): number;
  shale_prefill(tokens: number, n: number, start: number): number;
  shale_profile_step(token: number, pos: number, l0: number, l1: number, doEmb: number, doHead: number, reps: number, outCats: number, outLayers: number): number;
  shale_pool_init?(nThreads: number, outStackTopsPtr: number): number;
  shale_pool_set_master_wait?(canWait: number): void;
  shale_pool_set_oversubscribed?(over: number): void;
  shale_pool_threads?(): number;
  shale_pool_worker_units?(tid: number): number;
  shale_pool_reset_stats?(): void;
  shale_pool_shutdown?(): void;
}

export interface WasmCreateOptions {
  /** First transformer layer resident + with KV allocated in WASM (default: 0). */
  firstLayer?: number;
  /** One past last transformer layer resident + with KV allocated in WASM (default: nLayers). */
  lastLayer?: number;
  /** Copy `token_emb` into WASM linear memory (default: true iff `firstLayer === 0`). */
  includeEmb?: boolean;
  /** Copy `rms_final` + `lm_head` into WASM linear memory (default: true). */
  includeHead?: boolean;
  /** Optional SharedArrayBuffer multi-worker WASM binary (`build/web/shale_mt.wasm`). */
  wasmMt?: BufferSource | null;
  /** Target worker thread count (`'auto'` or `1..16`; default `'auto'` when `wasmMt` is supplied, else `1`). */
  threads?: number | 'auto';
}

export class WasmEngine implements Engine {
  name = 'wasm';
  x!: WasmExports;
  mem!: WebAssembly.Memory;
  cfg!: SilConfig;
  firstLayer = 0;
  lastLayer = 0;
  hasEmb = true;
  hasHead = true;
  numThreads = 1;
  isSharedMemory = false;
  private poolHelpers: PoolHelpersHandle | null = null;

  /**
   * @param wasm compiled module or bytes of shale.wasm
   * @param silInput .sil file ArrayBuffer or range-streamed SilByteSource
   * @param opts optional layer/section slice & SharedArrayBuffer worker-pool config
   */
  static async create(wasm: BufferSource | WebAssembly.Module, silInput: SilInput, opts: WasmCreateOptions = {}): Promise<WasmEngine> {
    const self = new WasmEngine();
    const isSource = isSilByteSource(silInput);
    self.cfg = isSource
      ? await readSilConfig(silInput)
      : (probeSilHeader(silInput) ?? parseSil(silInput).cfg);
    const totalBytes = silInput.byteLength;
    const nL = self.cfg.nLayers;
    const firstLayer = Math.max(0, Math.min(nL, opts.firstLayer ?? 0));
    const lastLayer = Math.max(firstLayer, Math.min(nL, opts.lastLayer ?? nL));
    const includeEmb = opts.includeEmb ?? (firstLayer === 0);
    const includeHead = opts.includeHead ?? true;
    self.firstLayer = firstLayer;
    self.lastLayer = lastLayer;
    self.hasEmb = includeEmb;
    self.hasHead = includeHead;

    const isFull = firstLayer === 0 && lastLayer === nL && includeEmb && includeHead;
    let sliceLen = totalBytes;
    let spans: [number, number][] | null = null;
    if (!isFull) {
      const lay = silLayout(self.cfg);
      if (lay.totalBytes > totalBytes) throw new Error('sil: truncated');
      spans = [[0, lay.headerBytes]];
      if (includeEmb) spans.push([lay.embOffset, lay.embBytes]);
      if (includeHead) spans.push([lay.headOffset, lay.headBytes]);
      if (lastLayer > firstLayer) {
        spans.push([lay.layersOffset + firstLayer * lay.layerBytes, (lastLayer - firstLayer) * lay.layerBytes]);
      }
      sliceLen = spans.reduce((acc, [, n]) => acc + n, 0);
    }
    if (sliceLen > MAX_WASM32_LOAD_BYTES) {
      throw new Error(`SKIP: model slice (${(sliceLen / 1048576).toFixed(0)} MB) exceeds wasm32 2 GiB single-engine cap; use WebGPU or Hybrid`);
    }

    const hwConc = opts.wasmMt ? await detectHardwareConcurrency() : 1;
    const targetThreads = opts.wasmMt
      ? chooseWasmThreads(self.cfg, {
          nLayers: lastLayer - firstLayer,
          hasHead: includeHead,
          requested: opts.threads ?? 'auto',
          hwConcurrency: hwConc,
        })
      : 1;
    const useSharedPool = Boolean(opts.wasmMt && targetThreads > 1 && canUseSharedWasmMemory());

    let sharedMem: WebAssembly.Memory | null = null;
    let wasmMtBytes: ArrayBuffer | null = null;
    if (useSharedPool) {
      const pages = computeSharedMemoryPages(sliceLen, self.cfg, lastLayer - firstLayer, includeHead, targetThreads);
      sharedMem = new WebAssembly.Memory({ initial: pages.initial, maximum: pages.maximum, shared: true });
      wasmMtBytes = toUnsharedArrayBuffer(opts.wasmMt!);
    }

    const envImports: WebAssembly.ModuleImports = {
      expf: (x: number) => Math.fround(Math.exp(x)),
      tanhf: (x: number) => Math.fround(Math.tanh(x)),
      powf: (a: number, b: number) => Math.fround(Math.pow(a, b)),
      sinf: (x: number) => Math.fround(Math.sin(x)),
      cosf: (x: number) => Math.fround(Math.cos(x)),
      now_ms: () => performance.now(),
    };
    if (sharedMem) envImports.memory = sharedMem;

    const mod = useSharedPool
      ? await WebAssembly.compile(wasmMtBytes!)
      : (wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm));
    const inst = await WebAssembly.instantiate(mod, { env: envImports });
    self.x = inst.exports as unknown as WasmExports;
    self.mem = sharedMem ?? self.x.memory!;
    self.isSharedMemory = Boolean(sharedMem);

    const srcArr = isSource ? null : new Uint8Array(silInput);
    const CHUNK = 32 * 1024 * 1024;
    const inBrowserMain = typeof document !== 'undefined';

    if (isFull) {
      const len = totalBytes;
      const ptr = self.x.shale_alloc(len) >>> 0;
      if (!ptr) throw new Error('wasm: out of memory loading model (' + len + ' bytes)');
      for (let off = 0; off < len; off += CHUNK) {
        const step = Math.min(CHUNK, len - off);
        if (srcArr) {
          new Uint8Array(self.mem.buffer, ptr + off, step).set(srcArr.subarray(off, off + step));
        } else {
          const chunkAb = await (silInput as Exclude<SilInput, ArrayBuffer>).sliceBytes(off, step);
          new Uint8Array(self.mem.buffer, ptr + off, step).set(new Uint8Array(chunkAb));
        }
        if (inBrowserMain && off + step < len) await new Promise((r) => setTimeout(r, 0));
      }
      if (inBrowserMain && len > CHUNK) await new Promise((r) => setTimeout(r, 0));
      const rc = self.x.shale_load(ptr, len);
      if (rc !== 0) throw new Error('wasm: shale_load failed (' + rc + ')');
      if (self.x.shale_create(0) !== 0) throw new Error('wasm: out of memory allocating state');
    } else {
      const ptr = self.x.shale_alloc(sliceLen) >>> 0;
      if (!ptr) throw new Error('wasm: out of memory loading model slice (' + sliceLen + ' bytes)');
      let dstOff = 0;
      let copiedSinceYield = 0;
      for (const [srcBase, byteLen] of spans!) {
        for (let off = 0; off < byteLen; off += CHUNK) {
          const step = Math.min(CHUNK, byteLen - off);
          if (srcArr) {
            new Uint8Array(self.mem.buffer, ptr + dstOff + off, step).set(srcArr.subarray(srcBase + off, srcBase + off + step));
          } else {
            const chunkAb = await (silInput as Exclude<SilInput, ArrayBuffer>).sliceBytes(srcBase + off, step);
            new Uint8Array(self.mem.buffer, ptr + dstOff + off, step).set(new Uint8Array(chunkAb));
          }
          copiedSinceYield += step;
          if (inBrowserMain && copiedSinceYield >= CHUNK) {
            copiedSinceYield = 0;
            await new Promise((r) => setTimeout(r, 0));
          }
        }
        dstOff += byteLen;
      }
      const rc = self.x.shale_load_slice(ptr, sliceLen, firstLayer, lastLayer, includeEmb ? 1 : 0, includeHead ? 1 : 0);
      if (rc !== 0) throw new Error('wasm: shale_load_slice failed (' + rc + ')');
      if (self.x.shale_create_range(firstLayer, lastLayer) !== 0) throw new Error('wasm: out of memory allocating sliced state');
    }

    if (useSharedPool && sharedMem && wasmMtBytes && self.x.shale_pool_init) {
      const nHelpers = targetThreads - 1;
      const topsPtr = self.x.shale_alloc(nHelpers * 4) >>> 0;
      if (!topsPtr) throw new Error('wasm: out of memory allocating worker stack table');
      const actualT = self.x.shale_pool_init(targetThreads, topsPtr);
      if (inBrowserMain) self.x.shale_pool_set_master_wait?.(0);
      self.x.shale_pool_set_oversubscribed?.(targetThreads > hwConc ? 1 : 0);
      if (actualT > 1) {
        const stackTops = new Uint32Array(self.mem.buffer, topsPtr, actualT - 1).slice();
        self.poolHelpers = await spawnPoolHelpers(wasmMtBytes, sharedMem, stackTops);
        self.numThreads = self.poolHelpers.numThreads;
      }
    }

    self.x.shale_heap_mark(); // everything allocated after this point is scratch (see prefill)
    return self;
  }

  memoryBytes(): number { return this.mem.buffer.byteLength; }

  /** Normalized per-thread work shares `[s_0, ..., s_{T-1}]` (`sum == 1`) measured across recent dispatches. */
  consumeWorkerShares(): number[] {
    if (this.numThreads <= 1 || !this.x.shale_pool_worker_units) return [1];
    const units = new Array<number>(this.numThreads);
    let sum = 0;
    for (let t = 0; t < this.numThreads; t++) {
      const u = this.x.shale_pool_worker_units(t) >>> 0;
      units[t] = u;
      sum += u;
    }
    this.x.shale_pool_reset_stats?.();
    if (sum <= 0) return units.fill(1 / this.numThreads);
    for (let t = 0; t < this.numThreads; t++) units[t] /= sum;
    return units;
  }

  destroy(): void {
    if (this.poolHelpers) {
      try { this.x.shale_pool_shutdown?.(); } catch { /* ignore */ }
      this.poolHelpers.terminate();
      this.poolHelpers = null;
    }
    this.numThreads = 1;
  }

  private f32(ptr: number, n: number): Float32Array { return new Float32Array(this.mem.buffer, ptr >>> 0, n); }
  resetKv(): void { this.x.shale_reset_kv(); }
  ffnSparsity(): number { return this.x.shale_ffn_sparsity(); }

  /** Copy of the first `n` positions of one layer's K or V cache (hybrid KV migration). */
  readKv(which: 'k' | 'v', layer: number, n: number): Float32Array {
    return this.f32(this.x.shale_kv_ptr(which === 'k' ? 0 : 1, layer), n * this.cfg.kvDim).slice();
  }
  writeKv(which: 'k' | 'v', layer: number, data: Float32Array, n: number): void {
    this.f32(this.x.shale_kv_ptr(which === 'k' ? 0 : 1, layer), n * this.cfg.kvDim).set(data.subarray(0, n * this.cfg.kvDim));
  }
  /** View (or unshared copy when backed by SharedArrayBuffer) of `[startPos, startPos + count)` KV rows for GPU upload. */
  readKvSlice(which: 'k' | 'v', layer: number, startPos: number, count: number): Float32Array {
    const base = (this.x.shale_kv_ptr(which === 'k' ? 0 : 1, layer) >>> 0) + startPos * this.cfg.kvDim * 4;
    const view = new Float32Array(this.mem.buffer, base, count * this.cfg.kvDim);
    return this.isSharedMemory ? view.slice() : view;
  }
  /** Write `[startPos, startPos + count)` KV rows directly into linear memory. */
  writeKvSlice(which: 'k' | 'v', layer: number, startPos: number, data: Float32Array, count: number): void {
    const base = (this.x.shale_kv_ptr(which === 'k' ? 0 : 1, layer) >>> 0) + startPos * this.cfg.kvDim * 4;
    new Float32Array(this.mem.buffer, base, count * this.cfg.kvDim).set(data.subarray(0, count * this.cfg.kvDim));
  }

  /** Hybrid hand-off: overwrite the residual stream (and V0 for value-residual models). */
  setHidden(x: Float32Array, v0?: Float32Array | null): void {
    this.f32(this.x.shale_x_ptr(), this.cfg.dModel).set(x);
    if (v0) this.f32(this.x.shale_v0_ptr(), this.cfg.kvDim).set(v0);
  }
  runLayers(pos: number, l0: number, l1: number): void { this.x.shale_layers(pos, l0, l1); }
  /** Batched multi-token CPU tail execution for concurrent 2-stage pipelined prefill. */
  runLayersBatch(startPos: number, count: number, l0: number, l1: number, packedXv0: Float32Array): void {
    if (count <= 0) return;
    this.x.shale_heap_release();
    try {
      const ptr = this.x.shale_alloc(packedXv0.byteLength) >>> 0;
      if (!ptr) throw new Error('wasm: out of scratch memory for pipelined batch');
      new Float32Array(this.mem.buffer, ptr, packedXv0.length).set(packedXv0);
      this.x.shale_layers_batch(startPos, count, l0, l1, ptr);
    } finally {
      this.x.shale_heap_release();
    }
  }
  head(): ForwardResult {
    const token = this.x.shale_head();
    return { token, logits: this.f32(this.x.shale_logits_ptr(), this.cfg.vocab).slice() };
  }
  headGreedy(recent?: Uint32Array, repPenalty = 1.0): number {
    if (recent && recent.length > 0 && repPenalty > 1.0) {
      this.x.shale_heap_release();
      try {
        const ptr = this.x.shale_alloc(recent.byteLength) >>> 0;
        if (!ptr) throw new Error('wasm: out of scratch memory for repPenalty');
        new Uint32Array(this.mem.buffer, ptr, recent.length).set(recent);
        return this.x.shale_head_penalized(ptr, recent.length, repPenalty);
      } finally {
        this.x.shale_heap_release();
      }
    }
    return this.x.shale_head();
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    const next = this.x.shale_forward(token, pos);
    return { token: next, logits: this.f32(this.x.shale_logits_ptr(), this.cfg.vocab).slice() };
  }

  async forwardGreedy(token: number, pos: number, recent?: Uint32Array, repPenalty = 1.0): Promise<number> {
    if (recent && recent.length > 0 && repPenalty > 1.0) {
      this.x.shale_heap_release();
      try {
        const ptr = this.x.shale_alloc(recent.byteLength) >>> 0;
        if (!ptr) throw new Error('wasm: out of scratch memory for repPenalty');
        new Uint32Array(this.mem.buffer, ptr, recent.length).set(recent);
        return this.x.shale_forward_penalized(token, pos, ptr, recent.length, repPenalty);
      } finally {
        this.x.shale_heap_release();
      }
    }
    return this.x.shale_forward(token, pos);
  }

  async forwardBurst(token: number, startPos: number, steps: number): Promise<Int32Array> {
    if (steps <= 0) return new Int32Array(0);
    this.x.shale_heap_release();
    try {
      const outPtr = this.x.shale_alloc(steps * 4) >>> 0;
      if (!outPtr) throw new Error('wasm: out of scratch memory for forwardBurst');
      const n = this.x.shale_forward_burst(token, startPos, steps, outPtr);
      return new Int32Array(this.mem.buffer, outPtr, n).slice();
    } finally {
      this.x.shale_heap_release();
    }
  }

  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    const n = tokens.length;
    if (n === 0) return;
    if (start + n > this.cfg.maxSeq) throw new Error('wasm: prefill beyond max_seq_len');
    this.x.shale_heap_release();
    try {
      const ptr = this.x.shale_alloc(n * 4) >>> 0;
      if (!ptr) throw new Error('wasm: out of scratch memory for prefill');
      new Int32Array(this.mem.buffer, ptr, n).set(tokens);
      this.x.shale_prefill(ptr, n, start);
    } finally {
      this.x.shale_heap_release();
    }
  }

  /** Profile one token across [l0, l1) (+ optional embed / lm_head) using adaptive multi-rep wall-clock timing. */
  async profileSegment(token: number, pos: number, l0: number, l1: number, doEmb: boolean, doHead: boolean): Promise<ProfileResult> {
    const c = this.cfg;
    const nL = Math.max(0, l1 - l0);
    const approxWeights = nL * (2 * c.dModel * c.qDim + 2 * c.dModel * c.kvDim + 3 * c.dModel * c.dFf) + (doHead ? c.dModel * c.vocab : 0);
    const reps = Math.max(1, Math.min(128, Math.round(25_000_000 / Math.max(1, approxWeights))));
    this.x.shale_heap_release();
    try {
      const nCat = DECODE_PROF_KEYS.length;
      const catsPtr = this.x.shale_alloc(nCat * 8) >>> 0;
      const layPtr = this.x.shale_alloc(Math.max(1, c.nLayers) * 8) >>> 0;
      if (!catsPtr || !layPtr) throw new Error('wasm: out of scratch memory for profile');
      this.x.shale_profile_step(token, pos, l0, l1, doEmb ? 1 : 0, doHead ? 1 : 0, reps, catsPtr, layPtr);
      const cats = new Float64Array(this.mem.buffer, catsPtr, nCat);
      const lays = new Float64Array(this.mem.buffer, layPtr, c.nLayers);
      const byKind: ProfileResult['byKind'] = {};
      let total = 0;
      DECODE_PROF_KEYS.forEach((k, i) => {
        const count = i === 0 ? (doEmb ? 1 : 0)
          : i === 8 || i === 9 ? (doHead ? 1 : 0)
          : i === 1 ? nL * (2 + (c.subln ? 2 : 0)) + (doHead ? 1 : 0)
          : i === 2 ? nL * 3
          : nL;
        byKind[k] = { ms: cats[i], count };
        total += cats[i];
      });
      const perLayer = Array.from(lays.subarray(l0, l1));
      const method = reps > 1 ? `cpu-wallclock(${reps}x)` : 'cpu-wallclock';
      return { method, byKind, perLayer, totalMs: total, cpuMs: total };
    } finally {
      this.x.shale_heap_release();
    }
  }

  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    return this.profileSegment(token, pos, 0, this.cfg.nLayers, true, true);
  }
}
