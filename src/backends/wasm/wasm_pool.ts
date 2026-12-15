// SharedArrayBuffer multi-worker WASM SIMD128 pool utilities: capability probing, adaptive thread
// count selection, exact shared WebAssembly.Memory sizing, and universal Browser/Node helper spawning.
import { QUANT, type SilConfig } from '../../core/web_silicon_format.js';

export const MAX_POOL_THREADS = 16;
const WASM_PAGE_BYTES = 65536;
const MAX_SHARED_PAGES = 32768; // 2 GiB (matches --max-memory=2147483648 in build_wasm.sh)

let cachedSharedSupport: boolean | null = null;

export function canUseSharedWasmMemory(): boolean {
  if (cachedSharedSupport !== null) return cachedSharedSupport;
  try {
    if (typeof SharedArrayBuffer === 'undefined') {
      cachedSharedSupport = false;
      return false;
    }
    if (typeof window !== 'undefined' && typeof crossOriginIsolated !== 'undefined' && !crossOriginIsolated) {
      cachedSharedSupport = false;
      return false;
    }
    const m = new WebAssembly.Memory({ initial: 1, maximum: 2, shared: true });
    cachedSharedSupport = m.buffer instanceof SharedArrayBuffer;
  } catch {
    cachedSharedSupport = false;
  }
  return cachedSharedSupport;
}

export async function detectHardwareConcurrency(): Promise<number> {
  if (typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number' && navigator.hardwareConcurrency > 0) {
    return navigator.hardwareConcurrency;
  }
  if (typeof Worker === 'undefined') {
    try {
      const osModName = 'node:os';
      const os = await import(osModName) as { availableParallelism?: () => number; cpus?: () => unknown[] };
      if (typeof os.availableParallelism === 'function') return os.availableParallelism();
      if (typeof os.cpus === 'function') return os.cpus().length || 4;
    } catch {
      // fall through
    }
  }
  return 4;
}

export function estimateActiveStreamBytes(cfg: SilConfig, nLayers = cfg.nLayers, hasHead = true): number {
  const bpw = cfg.quant === QUANT.FP32 ? 4.0 : cfg.quant === QUANT.Q4_0 ? 0.5625 : 0.205;
  const perLayer = (2 * cfg.qDim * cfg.dModel + 2 * cfg.kvDim * cfg.dModel + 3 * cfg.dFf * cfg.dModel) * bpw;
  const head = hasHead ? cfg.vocab * cfg.dModel * bpw : 0;
  return nLayers * perLayer + head;
}

/**
 * Choose zero-regret thread count for the SharedArrayBuffer WASM SIMD128 pool:
 *   - Explicit numeric override (`1..16`) is honored directly (when `SharedArrayBuffer` is supported).
 *   - Micro-models (< 1.5 MiB streamed/tok, e.g. Shale-2M `0.37 MiB`) stay on 1 thread because L1/L2
 *     single-thread execution takes < 100 us/tok and avoids cross-core barrier synchronization.
 *   - SLC/L2-resident small models (1.5-20 MiB, e.g. Shale-13M & Shale-25M) use up to 4 threads.
 *   - Bandwidth-bound models (>= 20 MiB, e.g. SmolLM2-135M/360M & TinyLlama-1.1B) scale up to 8
 *     Performance-core threads (`floor(hc * 0.65)` capped at 8 so big.LITTLE E-cores don't straggle).
 */
export function chooseWasmThreads(
  cfg: SilConfig,
  opts: { nLayers?: number; hasHead?: boolean; requested?: number | 'auto'; hwConcurrency?: number } = {},
): number {
  if (!canUseSharedWasmMemory()) return 1;
  const req = opts.requested ?? 'auto';
  if (typeof req === 'number' && Number.isFinite(req)) {
    return Math.max(1, Math.min(MAX_POOL_THREADS, Math.floor(req)));
  }
  const hc = Math.max(1, opts.hwConcurrency ?? 4);
  if (hc <= 1) return 1;
  const streamBytes = estimateActiveStreamBytes(cfg, opts.nLayers ?? cfg.nLayers, opts.hasHead ?? true);
  const mb = streamBytes / (1024 * 1024);
  if (mb < 1.5) return 1;
  if (mb < 4.0) return Math.max(2, Math.min(4, Math.floor(hc * 0.5)));
  if (mb < 20.0) return Math.max(2, Math.min(6, Math.floor(hc * 0.6)));
  // Saturate all Performance cores while leaving heterogeneous Efficiency cores (~25-30% of logical threads) unscheduled
  return Math.max(2, Math.min(10, Math.floor(hc * 0.75)));
}

export function computeSharedMemoryPages(
  silBytes: number,
  cfg: SilConfig,
  nLayers: number,
  hasHead: boolean,
  nThreads: number,
): { initial: number; maximum: number } {
  const kvBytes = 2 * Math.max(1, nLayers) * cfg.maxSeq * cfg.kvDim * 4;
  const qdim = cfg.qDim;
  let packBytes = 0;
  if (cfg.quant === QUANT.T158) {
    const estPack = (nLayers * (2 * qdim * cfg.dModel + 2 * cfg.kvDim * cfg.dModel + 3 * cfg.dFf * cfg.dModel)
      + (hasHead ? cfg.vocab * cfg.dModel : 0)) / 4;
    if (estPack <= 64 * 1024 * 1024) {
      // Packed 16-row tiles + int8 column-major W2^T
      packBytes = Math.ceil(estPack * 1.15) + nLayers * cfg.dFf * ((cfg.dModel + 15) & ~15) + 2 * 1024 * 1024;
    }
  }
  const maxDim = Math.max(cfg.dModel, qdim, cfg.dFf, cfg.vocab);
  const headroom = Math.min(12 * 1024 * 1024, Math.max(1536 * 1024, Math.ceil(silBytes * 0.04)));
  const scratchBytes = maxDim * 64 + cfg.nHeads * cfg.maxSeq * 4 + cfg.maxSeq * cfg.headDim * 4 + nThreads * 65536 + headroom;
  const totalBytes = silBytes + kvBytes + packBytes + scratchBytes;
  const initial = Math.min(MAX_SHARED_PAGES, Math.max(32, Math.ceil(totalBytes / WASM_PAGE_BYTES)));
  const maximum = Math.min(MAX_SHARED_PAGES, Math.max(initial + 128, Math.ceil(initial * 1.15)));
  return { initial, maximum };
}

export function toUnsharedArrayBuffer(src: BufferSource): ArrayBuffer {
  if (src instanceof ArrayBuffer) return src.slice(0);
  if (ArrayBuffer.isView(src)) {
    const out = new Uint8Array(src.byteLength);
    out.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength));
    return out.buffer;
  }
  return new ArrayBuffer(0);
}

export interface PoolHelpersHandle {
  readonly numThreads: number;
  terminate(): void;
}

export async function spawnPoolHelpers(
  wasmMtBytes: ArrayBuffer,
  memory: WebAssembly.Memory,
  stackTops: ArrayLike<number>,
): Promise<PoolHelpersHandle> {
  const nHelpers = stackTops.length;
  if (nHelpers <= 0) {
    return { numThreads: 1, terminate: () => {} };
  }
  const workerUrl = new URL('./wasm_pool_worker.js', import.meta.url);

  if (typeof Worker !== 'undefined') {
    const workers: Worker[] = [];
    try {
      const ready = Array.from({ length: nHelpers }, (_, idx) => {
        const tid = idx + 1;
        const w = new Worker(workerUrl, { type: 'module' });
        workers.push(w);
        return new Promise<void>((resolve, reject) => {
          w.onmessage = (ev: MessageEvent) => {
            const d = ev.data as { ok?: boolean; error?: string };
            if (d?.ok) resolve();
            else reject(new Error(d?.error ?? `wasm pool helper ${tid} init failed`));
          };
          w.onerror = (ev: ErrorEvent) => reject(new Error(ev.message || `wasm pool helper ${tid} error`));
          w.postMessage({ wasm: wasmMtBytes, memory, tid, stackTop: stackTops[idx] });
        });
      });
      await Promise.all(ready);
      return {
        numThreads: nHelpers + 1,
        terminate: () => {
          for (const w of workers) {
            try { w.terminate(); } catch { /* ignore */ }
          }
          workers.length = 0;
        },
      };
    } catch (e) {
      for (const w of workers) {
        try { w.terminate(); } catch { /* ignore */ }
      }
      throw e;
    }
  }

  // Node.js `node:worker_threads` path (loaded dynamically so browser ES modules never import node:*)
  const nodeModName = 'node:worker_threads';
  const wt = await import(nodeModName) as {
    Worker: new (url: URL) => {
      once(ev: string, fn: (arg: unknown) => void): void;
      postMessage(msg: unknown): void;
      terminate(): Promise<number>;
      unref(): void;
    };
  };
  const workers: InstanceType<typeof wt.Worker>[] = [];
  try {
    const ready = Array.from({ length: nHelpers }, (_, idx) => {
      const tid = idx + 1;
      const w = new wt.Worker(workerUrl);
      w.unref();
      workers.push(w);
      return new Promise<void>((resolve, reject) => {
        w.once('message', (raw: unknown) => {
          const d = raw as { ok?: boolean; error?: string };
          if (d?.ok) resolve();
          else reject(new Error(d?.error ?? `node wasm pool helper ${tid} init failed`));
        });
        w.once('error', (err: unknown) => reject(err instanceof Error ? err : new Error(String(err))));
        w.postMessage({ wasm: wasmMtBytes, memory, tid, stackTop: stackTops[idx] });
      });
    });
    await Promise.all(ready);
    return {
      numThreads: nHelpers + 1,
      terminate: () => {
        for (const w of workers) {
          try { void w.terminate(); } catch { /* ignore */ }
        }
        workers.length = 0;
      },
    };
  } catch (e) {
    for (const w of workers) {
      try { void w.terminate(); } catch { /* ignore */ }
    }
    throw e;
  }
}
