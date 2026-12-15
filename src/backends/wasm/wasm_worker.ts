// Dedicated Web Worker coordinator (Worker 0) for freestanding shale.wasm / shale_mt.wasm so large
// models (e.g. 805 MiB TinyLlama-1.1B) allocate, load, prefill, and coordinate N-thread SIMD128 decode
// completely off the browser's main UI thread.
import { parseSil, type SilConfig } from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type ProfileResult } from '../web_backend.js';

interface WasmExports {
  memory?: WebAssembly.Memory;
  shale_alloc(bytes: number): number;
  shale_heap_mark(): void;
  shale_heap_release(): void;
  shale_load(ptr: number, len: number): number;
  shale_create(firstLayer: number): number;
  shale_reset_kv(): void;
  shale_logits_ptr(): number;
  shale_ffn_sparsity(): number;
  shale_forward(token: number, pos: number): number;
  shale_forward_penalized(token: number, pos: number, recentPtr: number, nRecent: number, repPen: number): number;
  shale_forward_burst(firstToken: number, startPos: number, steps: number, outPtr: number): number;
  shale_prefill(tokens: number, n: number, start: number): number;
  shale_profile_step(token: number, pos: number, l0: number, l1: number, doEmb: number, doHead: number, reps: number, outCats: number, outLayers: number): number;
  shale_pool_init?(nThreads: number, outStackTopsPtr: number): number;
  shale_pool_set_oversubscribed?(over: number): void;
  shale_pool_worker_units?(tid: number): number;
  shale_pool_reset_stats?(): void;
  shale_pool_shutdown?(): void;
}

let x: WasmExports | null = null;
let mem: WebAssembly.Memory | null = null;
let cfg: SilConfig | null = null;
let blobPtr = 0;
let blobLen = 0;
let numThreads = 1;

const scope = self as unknown as {
  onmessage: ((ev: MessageEvent) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

function consumeShares(): number[] {
  if (!x || numThreads <= 1 || !x.shale_pool_worker_units) return [1];
  const units = new Array<number>(numThreads);
  let sum = 0;
  for (let t = 0; t < numThreads; t++) {
    const u = x.shale_pool_worker_units(t) >>> 0;
    units[t] = u;
    sum += u;
  }
  x.shale_pool_reset_stats?.();
  if (sum <= 0) return units.fill(1 / numThreads);
  for (let t = 0; t < numThreads; t++) units[t] /= sum;
  return units;
}

scope.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data as Record<string, unknown>;
  const id = msg.id as number | undefined;
  const cmd = msg.cmd as string;
  try {
    if (cmd === 'alloc') {
      const wasmSrc = msg.wasm as BufferSource | WebAssembly.Module;
      const totalLen = msg.totalLen as number;
      const sharedMemory = (msg.sharedMemory as WebAssembly.Memory | undefined) ?? null;
      const envImports: WebAssembly.ModuleImports = {
        expf: (v: number) => Math.fround(Math.exp(v)),
        tanhf: (v: number) => Math.fround(Math.tanh(v)),
        powf: (a: number, b: number) => Math.fround(Math.pow(a, b)),
        sinf: (v: number) => Math.fround(Math.sin(v)),
        cosf: (v: number) => Math.fround(Math.cos(v)),
        now_ms: () => performance.now(),
      };
      if (sharedMemory) envImports.memory = sharedMemory;
      const mod = wasmSrc instanceof WebAssembly.Module ? wasmSrc : await WebAssembly.compile(wasmSrc);
      const inst = await WebAssembly.instantiate(mod, { env: envImports });
      x = inst.exports as unknown as WasmExports;
      mem = sharedMemory ?? x.memory!;
      blobLen = totalLen;
      blobPtr = x.shale_alloc(totalLen) >>> 0;
      if (!blobPtr) throw new Error(`wasm worker: out of memory allocating ${totalLen} bytes`);
      numThreads = 1;
      scope.postMessage({ id, ok: true });
      return;
    }

    if (cmd === 'chunk') {
      if (!x || !mem) throw new Error('wasm worker: not initialized');
      const off = msg.off as number;
      const slice = new Uint8Array(msg.slice as ArrayBuffer);
      new Uint8Array(mem.buffer, blobPtr + off, slice.byteLength).set(slice);
      return;
    }

    if (cmd === 'finalize') {
      if (!x || !mem) throw new Error('wasm worker: missing state on finalize');
      const rc = x.shale_load(blobPtr, blobLen);
      if (rc !== 0) throw new Error(`wasm worker: shale_load failed (${rc})`);
      if (x.shale_create(0) !== 0) throw new Error('wasm worker: out of memory allocating KV/scratch');

      const reqThreads = Math.max(1, Number(msg.targetThreads ?? 1));
      let stackTops: number[] = [];
      if (reqThreads > 1 && x.shale_pool_init) {
        const topsPtr = x.shale_alloc((reqThreads - 1) * 4) >>> 0;
        if (!topsPtr) throw new Error('wasm worker: out of memory allocating worker stack table');
        const actualT = x.shale_pool_init(reqThreads, topsPtr);
        const hwC = Math.max(1, Number(msg.hwConcurrency ?? reqThreads));
        x.shale_pool_set_oversubscribed?.(reqThreads > hwC ? 1 : 0);
        if (actualT > 1) {
          numThreads = actualT;
          stackTops = Array.from(new Uint32Array(mem.buffer, topsPtr, actualT - 1));
        }
      }

      x.shale_heap_mark();
      // Copy 64-byte header into an unshared Uint8Array so DataView works across ArrayBuffer & SharedArrayBuffer
      const hdrCopy = new Uint8Array(mem.buffer, blobPtr, 64).slice();
      const dv = new DataView(hdrCopy.buffer);
      cfg = {
        magic: dv.getUint32(0, true),
        version: dv.getUint32(4, true),
        vocab: dv.getInt32(8, true),
        dModel: dv.getInt32(12, true),
        nLayers: dv.getInt32(16, true),
        nHeads: dv.getInt32(20, true),
        nKvHeads: dv.getInt32(24, true),
        headDim: dv.getInt32(28, true),
        dFf: dv.getInt32(32, true),
        maxSeq: dv.getInt32(36, true),
        ropeTheta: dv.getFloat32(40, true),
        rmsEps: dv.getFloat32(44, true),
        quant: dv.getInt32(48, true),
        tied: dv.getInt32(52, true),
        subln: dv.getInt32(56, true),
        flags: dv.getUint32(60, true),
        qDim: dv.getInt32(20, true) * dv.getInt32(28, true),
        kvDim: dv.getInt32(24, true) * dv.getInt32(28, true),
      };
      void parseSil;
      scope.postMessage({ id, ok: true, memBytes: mem.buffer.byteLength, numThreads, stackTops });
      return;
    }

    if (cmd === 'shutdownPool') {
      x?.shale_pool_shutdown?.();
      scope.postMessage({ id, ok: true });
      return;
    }

    if (cmd === 'resetKv') {
      x?.shale_reset_kv();
      return;
    }

    if (cmd === 'forward') {
      if (!x || !mem || !cfg) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const token = x.shale_forward(msg.token as number, msg.pos as number);
      if (token < 0) throw new Error('wasm worker: forward failed');
      const logitsPtr = x.shale_logits_ptr() >>> 0;
      const logits = new Float32Array(mem.buffer, logitsPtr, cfg.vocab).slice();
      const cpuMs = performance.now() - t0;
      scope.postMessage(
        {
          id, ok: true, token, logitsBuf: logits.buffer, cpuMs,
          sparsity: x.shale_ffn_sparsity(), memBytes: mem.buffer.byteLength,
          workerShares: consumeShares(),
        },
        [logits.buffer],
      );
      return;
    }

    if (cmd === 'forwardGreedy') {
      if (!x || !mem || !cfg) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const recent = msg.recent as Uint32Array | undefined;
      const repPen = (msg.repPenalty as number | undefined) ?? 1.0;
      let token: number;
      if (recent && recent.length > 0 && repPen > 1.0) {
        const ptr = x.shale_alloc(recent.byteLength) >>> 0;
        if (!ptr) throw new Error('wasm worker: out of memory in forwardGreedy');
        new Uint32Array(mem.buffer, ptr, recent.length).set(recent);
        token = x.shale_forward_penalized(msg.token as number, msg.pos as number, ptr, recent.length, repPen);
        x.shale_heap_release();
      } else {
        token = x.shale_forward(msg.token as number, msg.pos as number);
      }
      if (token < 0) throw new Error('wasm worker: forwardGreedy failed');
      const cpuMs = performance.now() - t0;
      scope.postMessage({
        id, ok: true, token, cpuMs,
        sparsity: x.shale_ffn_sparsity(), memBytes: mem.buffer.byteLength,
        workerShares: consumeShares(),
      });
      return;
    }

    if (cmd === 'forwardBurst') {
      if (!x || !mem || !cfg) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const steps = msg.steps as number;
      const ptr = x.shale_alloc(steps * 4) >>> 0;
      if (!ptr) throw new Error('wasm worker: out of memory in forwardBurst');
      const rc = x.shale_forward_burst(msg.token as number, msg.startPos as number, steps, ptr);
      const out = rc === steps ? new Int32Array(mem.buffer, ptr, steps).slice() : null;
      x.shale_heap_release();
      if (!out) throw new Error('wasm worker: forwardBurst failed');
      const cpuMs = performance.now() - t0;
      scope.postMessage(
        {
          id, ok: true, tokensBuf: out.buffer, cpuMs,
          sparsity: x.shale_ffn_sparsity(), memBytes: mem.buffer.byteLength,
          workerShares: consumeShares(),
        },
        [out.buffer],
      );
      return;
    }

    if (cmd === 'prefill') {
      if (!x || !mem) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const toks = msg.tokens as Int32Array;
      const start = msg.start as number;
      const ptr = x.shale_alloc(toks.length * 4) >>> 0;
      if (!ptr) throw new Error('wasm worker: out of memory in prefill');
      new Int32Array(mem.buffer, ptr, toks.length).set(toks);
      const rc = x.shale_prefill(ptr, toks.length, start);
      x.shale_heap_release();
      if (rc !== 0) throw new Error('wasm worker: prefill out of range');
      const cpuMs = performance.now() - t0;
      scope.postMessage({
        id, ok: true, cpuMs,
        sparsity: x.shale_ffn_sparsity(), memBytes: mem.buffer.byteLength,
        workerShares: consumeShares(),
      });
      return;
    }

    if (cmd === 'profile') {
      if (!x || !mem || !cfg) throw new Error('wasm worker: not ready');
      const nL = cfg.nLayers;
      const approxWeights = nL * (2 * cfg.dModel * cfg.qDim + 2 * cfg.dModel * cfg.kvDim + 3 * cfg.dModel * cfg.dFf) + cfg.dModel * cfg.vocab;
      const reps = Math.max(1, Math.min(128, Math.round(60_000_000 / Math.max(1, approxWeights))));
      const ptr = x.shale_alloc((10 + Math.max(1, nL)) * 8) >>> 0;
      if (!ptr) throw new Error('wasm worker: out of memory in profile');
      x.shale_profile_step(msg.token as number, msg.pos as number, 0, nL, 1, 1, reps, ptr, ptr + 80);
      const cats = new Float64Array(mem.buffer, ptr, 10);
      const perLayer = Array.from(new Float64Array(mem.buffer, ptr + 80, nL));
      const counts = [1, nL * (2 + (cfg.subln ? 2 : 0)) + 1, nL * 3, nL, nL, nL, nL, nL, 1, 1];
      const byKind: ProfileResult['byKind'] = {};
      let total = 0;
      DECODE_PROF_KEYS.forEach((k, i) => {
        if (counts[i] > 0 || cats[i] > 0) byKind[k] = { ms: cats[i], count: counts[i] };
        total += cats[i];
      });
      x.shale_heap_release();
      const tag = numThreads > 1 ? `cpu-wallclock-${numThreads}T` : 'cpu-wallclock';
      const method = reps > 1 ? `${tag}(${reps}x)` : tag;
      const res: ProfileResult = { method, byKind, perLayer, totalMs: total, cpuMs: total, gpuMs: 0 };
      scope.postMessage({ id, ok: true, profile: res });
      return;
    }
  } catch (err) {
    scope.postMessage({ id, ok: false, error: (err as Error).message ?? String(err) });
  }
};
