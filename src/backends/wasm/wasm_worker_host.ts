// Main-thread Engine proxy around wasm_worker.ts: streams .sil bytes in 16 MiB transferable slices
// with frame yields so loading & running 805+ MiB WASM models never blocks the browser UI, and
// worker.terminate() immediately reclaims WASM linear memory on model switch.
import { parseSil, type SilConfig } from '../../core/web_silicon_format.js';
import type { Engine, ForwardResult, ProfileResult } from '../web_backend.js';

type Pending = { resolve: (v: Record<string, unknown>) => void; reject: (e: Error) => void };

export class WasmWorkerEngine implements Engine {
  name = 'wasm';
  cfg!: SilConfig;
  memBytes = 0;
  lastCpuMs = 0;
  private worker!: Worker;
  private nextId = 1;
  private pending = new Map<number, Pending>();
  private lastSparsity = 0;

  static async create(wasm: BufferSource | WebAssembly.Module, silBuffer: ArrayBuffer): Promise<WasmWorkerEngine> {
    const self = new WasmWorkerEngine();
    self.cfg = parseSil(silBuffer).cfg;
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
      const wasmPayload = wasm instanceof WebAssembly.Module
        ? wasm
        : (ArrayBuffer.isView(wasm)
            ? wasm.buffer.slice(wasm.byteOffset, wasm.byteOffset + wasm.byteLength)
            : wasm.slice(0));
      await self.rpc({ cmd: 'alloc', wasm: wasmPayload, totalLen: silBuffer.byteLength });

      const len = silBuffer.byteLength;
      const CHUNK = 16 * 1024 * 1024;
      for (let off = 0; off < len; off += CHUNK) {
        const slice = silBuffer.slice(off, Math.min(len, off + CHUNK));
        w.postMessage({ cmd: 'chunk', off, slice }, [slice]);
        if (off + CHUNK < len) await new Promise((r) => setTimeout(r, 0));
      }

      const fin = await self.rpc({ cmd: 'finalize' });
      self.memBytes = (fin.memBytes as number) ?? len;
      return self;
    } catch (e) {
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

  resetKv(): void {
    this.lastSparsity = 0;
    this.worker.postMessage({ cmd: 'resetKv' });
  }

  ffnSparsity(): number {
    return this.lastSparsity;
  }

  destroy(): void {
    this.worker.terminate();
    const err = new Error('cancelled');
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    const r = await this.rpc({ cmd: 'forward', token, pos });
    this.lastSparsity = (r.sparsity as number) ?? this.lastSparsity;
    this.memBytes = (r.memBytes as number) ?? this.memBytes;
    this.lastCpuMs = (r.cpuMs as number) ?? 0;
    return { token: r.token as number, logits: new Float32Array(r.logitsBuf as ArrayBuffer) };
  }

  async forwardGreedy(token: number, pos: number, recent?: Uint32Array, repPenalty = 1.0): Promise<number> {
    const payload: Record<string, unknown> = { cmd: 'forwardGreedy', token, pos };
    if (recent && recent.length > 0 && repPenalty > 1.0) {
      payload.recent = recent;
      payload.repPenalty = repPenalty;
    }
    const r = await this.rpc(payload);
    this.lastSparsity = (r.sparsity as number) ?? this.lastSparsity;
    this.memBytes = (r.memBytes as number) ?? this.memBytes;
    this.lastCpuMs = (r.cpuMs as number) ?? 0;
    return r.token as number;
  }

  async forwardBurst(token: number, startPos: number, steps: number): Promise<Int32Array> {
    if (steps <= 0) return new Int32Array(0);
    const r = await this.rpc({ cmd: 'forwardBurst', token, startPos, steps });
    this.lastSparsity = (r.sparsity as number) ?? this.lastSparsity;
    this.memBytes = (r.memBytes as number) ?? this.memBytes;
    this.lastCpuMs = (r.cpuMs as number) ?? 0;
    return new Int32Array(r.tokensBuf as ArrayBuffer);
  }

  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    const arr = Int32Array.from(tokens);
    const r = await this.rpc({ cmd: 'prefill', tokens: arr, start }, [arr.buffer]);
    this.lastSparsity = (r.sparsity as number) ?? this.lastSparsity;
    this.memBytes = (r.memBytes as number) ?? this.memBytes;
    this.lastCpuMs = (r.cpuMs as number) ?? 0;
  }

  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    const r = await this.rpc({ cmd: 'profile', token, pos });
    return r.profile as ProfileResult;
  }
}
