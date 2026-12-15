// Main-thread Engine proxy around wasm_worker.ts (+ optional top-level wasm_pool_worker.ts helpers):
// streams .sil bytes in 16 MiB transferable slices (from ArrayBuffer or SilByteSource) with frame yields
// so loading & running 805 MiB – 1.4 GiB WASM models never blocks the browser UI or duplicates JS heap buffers.
import {
  isSilByteSource, parseSil, probeSilHeader, readSilConfig,
  type SilConfig, type SilInput,
} from '../../core/web_silicon_format.js';
import type { Engine, ForwardResult, ProfileResult } from '../web_backend.js';
import {
  canUseSharedWasmMemory, chooseWasmThreads, computeSharedMemoryPages, detectHardwareConcurrency,
  spawnPoolHelpers, toUnsharedArrayBuffer, type PoolHelpersHandle,
} from './wasm_pool.js';

const MAX_WASM32_LOAD_BYTES = 2048 * 1024 * 1024 - 64 * 1024 * 1024;

type Pending = { resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void };

export interface WasmWorkerOptions {
  wasmMt?: BufferSource | null;
  threads?: number | 'auto';
}

export class WasmWorkerEngine implements Engine {
  name = 'wasm';
  cfg!: SilConfig;
  memBytes = 0;
  lastCpuMs = 0;
  numThreads = 1;
  lastWorkerShares: number[] = [1];
  private worker!: Worker;
  private poolHelpers: PoolHelpersHandle | null = null;
  private nextId = 1;
  private pending = new Map<number, Pending>();
  private lastSparsity = 0;

  static async create(
    wasm: BufferSource | WebAssembly.Module,
    silInput: SilInput,
    opts: WasmWorkerOptions = {},
  ): Promise<WasmWorkerEngine> {
    const self = new WasmWorkerEngine();
    const isSource = isSilByteSource(silInput);
    const totalLen = silInput.byteLength;
    if (totalLen > MAX_WASM32_LOAD_BYTES) {
      throw new Error(`SKIP: model (${(totalLen / 1048576).toFixed(0)} MB) exceeds wasm32 2 GiB single-engine cap; use WebGPU or Hybrid`);
    }
    self.cfg = isSource
      ? await readSilConfig(silInput)
      : (probeSilHeader(silInput) ?? parseSil(silInput).cfg);

    const hwConc = opts.wasmMt ? await detectHardwareConcurrency() : 1;
    const targetThreads = opts.wasmMt
      ? chooseWasmThreads(self.cfg, { requested: opts.threads ?? 'auto', hwConcurrency: hwConc })
      : 1;
    const useSharedPool = Boolean(opts.wasmMt && targetThreads > 1 && canUseSharedWasmMemory());

    let sharedMemory: WebAssembly.Memory | null = null;
    let wasmMtBytes: ArrayBuffer | null = null;
    if (useSharedPool) {
      const pages = computeSharedMemoryPages(totalLen, self.cfg, self.cfg.nLayers, true, targetThreads);
      sharedMemory = new WebAssembly.Memory({ initial: pages.initial, maximum: pages.maximum, shared: true });
      wasmMtBytes = toUnsharedArrayBuffer(opts.wasmMt!);
    }

    const w = new Worker(new URL('./wasm_worker.js', import.meta.url), { type: 'module' });
    self.worker = w;
    w.onmessage = (ev: MessageEvent) => {
      const m = ev.data as Record<string, unknown>;
      const id = m.id as number | undefined;
      if (id === undefined) return;
      const p = self.pending.get(id);
      if (!p) return;
      self.pending.delete(id);
      if (m.ok) p.resolve(m);
      else p.reject(new Error(String(m.error ?? 'wasm worker failed')));
    };
    w.onerror = (ev: ErrorEvent) => {
      const err = new Error(ev.message || 'wasm worker uncaught error');
      for (const p of self.pending.values()) p.reject(err);
      self.pending.clear();
    };

    try {
      const wasmPayload = useSharedPool
        ? wasmMtBytes!
        : (wasm instanceof WebAssembly.Module
            ? wasm
            : toUnsharedArrayBuffer(wasm));
      await self.rpc({ cmd: 'alloc', wasm: wasmPayload, totalLen, sharedMemory });

      const CHUNK = 16 * 1024 * 1024;
      for (let off = 0; off < totalLen; off += CHUNK) {
        const step = Math.min(CHUNK, totalLen - off);
        const slice = isSource
          ? await silInput.sliceBytes(off, step)
          : silInput.slice(off, off + step);
        w.postMessage({ cmd: 'chunk', off, slice }, [slice]);
        if (off + step < totalLen) await new Promise((r) => setTimeout(r, 0));
      }

      const fin = await self.rpc({ cmd: 'finalize', targetThreads: useSharedPool ? targetThreads : 1, hwConcurrency: hwConc });
      self.memBytes = (fin.memBytes as number) ?? totalLen;
      const stackTops = (fin.stackTops as number[] | undefined) ?? [];
      if (useSharedPool && sharedMemory && wasmMtBytes && stackTops.length > 0) {
        self.poolHelpers = await spawnPoolHelpers(wasmMtBytes, sharedMemory, stackTops);
        self.numThreads = self.poolHelpers.numThreads;
        self.lastWorkerShares = new Array<number>(self.numThreads).fill(1 / self.numThreads);
      } else {
        self.numThreads = 1;
        self.lastWorkerShares = [1];
      }
      return self;
    } catch (e) {
      self.poolHelpers?.terminate();
      self.poolHelpers = null;
      w.terminate();
      throw e;
    }
  }

  private rpc(payload: Record<string, unknown>, transfer?: Transferable[]): Promise<Record<string, unknown>> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      if (transfer) this.worker.postMessage({ ...payload, id }, transfer);
      else this.worker.postMessage({ ...payload, id });
    });
  }

  private captureTelemetry(r: Record<string, unknown>): void {
    this.lastSparsity = (r.sparsity as number) ?? this.lastSparsity;
    this.memBytes = (r.memBytes as number) ?? this.memBytes;
    this.lastCpuMs = (r.cpuMs as number) ?? 0;
    if (Array.isArray(r.workerShares) && r.workerShares.length > 0) {
      this.lastWorkerShares = r.workerShares as number[];
    }
  }

  resetKv(): void {
    this.lastSparsity = 0;
    this.worker.postMessage({ cmd: 'resetKv' });
  }

  ffnSparsity(): number {
    return this.lastSparsity;
  }

  destroy(): void {
    this.poolHelpers?.terminate();
    this.poolHelpers = null;
    this.worker.terminate();
    const err = new Error('cancelled');
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    const r = await this.rpc({ cmd: 'forward', token, pos });
    this.captureTelemetry(r);
    return { token: r.token as number, logits: new Float32Array(r.logitsBuf as ArrayBuffer) };
  }

  async forwardGreedy(token: number, pos: number, recent?: Uint32Array, repPenalty = 1.0): Promise<number> {
    const payload: Record<string, unknown> = { cmd: 'forwardGreedy', token, pos };
    if (recent && recent.length > 0 && repPenalty > 1.0) {
      payload.recent = recent;
      payload.repPenalty = repPenalty;
    }
    const r = await this.rpc(payload);
    this.captureTelemetry(r);
    return r.token as number;
  }

  async forwardBurst(token: number, startPos: number, steps: number): Promise<Int32Array> {
    if (steps <= 0) return new Int32Array(0);
    const r = await this.rpc({ cmd: 'forwardBurst', token, startPos, steps });
    this.captureTelemetry(r);
    return new Int32Array(r.tokensBuf as ArrayBuffer);
  }

  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    const arr = Int32Array.from(tokens);
    const r = await this.rpc({ cmd: 'prefill', tokens: arr, start }, [arr.buffer]);
    this.captureTelemetry(r);
  }

  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    const r = await this.rpc({ cmd: 'profile', token, pos });
    return r.profile as ProfileResult;
  }
}
