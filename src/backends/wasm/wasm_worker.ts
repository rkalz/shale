// Dedicated Web Worker host for freestanding shale.wasm so large models (e.g. 805 MiB TinyLlama-1.1B)
// allocate, load, prefill, and decode completely off the browser's main UI thread.
import { parseSil, type SilConfig } from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type ProfileResult } from '../web_backend.js';

interface WasmExports {
  memory: WebAssembly.Memory;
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
}

let x: WasmExports | null = null;
let cfg: SilConfig | null = null;
let blobPtr = 0;
let blobLen = 0;
let headerCopy: Uint8Array | null = null;

const scope = self as unknown as {
  onmessage: ((ev: MessageEvent) => void) | null;
  postMessage: (message: unknown, transfer?: Transferable[]) => void;
};

scope.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data as Record<string, unknown>;
  const id = msg.id as number | undefined;
  const cmd = msg.cmd as string;
  try {
    if (cmd === 'alloc') {
      const wasmSrc = msg.wasm as BufferSource | WebAssembly.Module;
      const totalLen = msg.totalLen as number;
      const imports = {
        env: {
          expf: (v: number) => Math.fround(Math.exp(v)),
          tanhf: (v: number) => Math.fround(Math.tanh(v)),
          powf: (a: number, b: number) => Math.fround(Math.pow(a, b)),
          sinf: (v: number) => Math.fround(Math.sin(v)),
          cosf: (v: number) => Math.fround(Math.cos(v)),
          now_ms: () => performance.now(),
        },
      };
      const mod = wasmSrc instanceof WebAssembly.Module ? wasmSrc : await WebAssembly.compile(wasmSrc);
      const inst = await WebAssembly.instantiate(mod, imports);
      x = inst.exports as unknown as WasmExports;
      blobLen = totalLen;
      blobPtr = x.shale_alloc(totalLen) >>> 0;
      if (!blobPtr) throw new Error(`wasm worker: out of memory allocating ${totalLen} bytes`);
      headerCopy = new Uint8Array(64);
      scope.postMessage({ id, ok: true });
      return;
    }

    if (cmd === 'chunk') {
      if (!x) throw new Error('wasm worker: not initialized');
      const off = msg.off as number;
      const slice = new Uint8Array(msg.slice as ArrayBuffer);
      new Uint8Array(x.memory.buffer, blobPtr + off, slice.byteLength).set(slice);
      if (off < 64 && headerCopy) {
        const end = Math.min(64 - off, slice.byteLength);
        headerCopy.set(slice.subarray(0, end), off);
      }
      return;
    }

    if (cmd === 'finalize') {
      if (!x || !headerCopy) throw new Error('wasm worker: missing state on finalize');
      const rc = x.shale_load(blobPtr, blobLen);
      if (rc !== 0) throw new Error(`wasm worker: shale_load failed (${rc})`);
      if (x.shale_create(0) !== 0) throw new Error('wasm worker: out of memory allocating KV/scratch');
      x.shale_heap_mark();
      // Parse 64-byte header from WASM linear memory without duplicating weights
      const hdrBuf = x.memory.buffer.slice(blobPtr, blobPtr + 64);
      const dv = new DataView(hdrBuf);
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
      headerCopy = null;
      scope.postMessage({ id, ok: true, memBytes: x.memory.buffer.byteLength });
      return;
    }

    if (cmd === 'resetKv') {
      x?.shale_reset_kv();
      return;
    }

    if (cmd === 'forward') {
      if (!x || !cfg) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const token = x.shale_forward(msg.token as number, msg.pos as number);
      if (token < 0) throw new Error('wasm worker: forward failed');
      const logitsPtr = x.shale_logits_ptr() >>> 0;
      const logits = new Float32Array(x.memory.buffer, logitsPtr, cfg.vocab).slice();
      const cpuMs = performance.now() - t0;
      scope.postMessage(
        { id, ok: true, token, logitsBuf: logits.buffer, cpuMs, sparsity: x.shale_ffn_sparsity(), memBytes: x.memory.buffer.byteLength },
        [logits.buffer],
      );
      return;
    }

    if (cmd === 'forwardGreedy') {
      if (!x || !cfg) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const recent = msg.recent as Uint32Array | undefined;
      const repPen = (msg.repPenalty as number | undefined) ?? 1.0;
      let token: number;
      if (recent && recent.length > 0 && repPen > 1.0) {
        const ptr = x.shale_alloc(recent.byteLength) >>> 0;
        if (!ptr) throw new Error('wasm worker: out of memory in forwardGreedy');
        new Uint32Array(x.memory.buffer, ptr, recent.length).set(recent);
        token = x.shale_forward_penalized(msg.token as number, msg.pos as number, ptr, recent.length, repPen);
        x.shale_heap_release();
      } else {
        token = x.shale_forward(msg.token as number, msg.pos as number);
      }
      if (token < 0) throw new Error('wasm worker: forwardGreedy failed');
      const cpuMs = performance.now() - t0;
      scope.postMessage({
        id, ok: true, token, cpuMs, sparsity: x.shale_ffn_sparsity(), memBytes: x.memory.buffer.byteLength,
      });
      return;
    }

    if (cmd === 'forwardBurst') {
      if (!x || !cfg) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const steps = msg.steps as number;
      const ptr = x.shale_alloc(steps * 4) >>> 0;
      if (!ptr) throw new Error('wasm worker: out of memory in forwardBurst');
      const rc = x.shale_forward_burst(msg.token as number, msg.startPos as number, steps, ptr);
      const out = rc === steps ? new Int32Array(x.memory.buffer, ptr, steps).slice() : null;
      x.shale_heap_release();
      if (!out) throw new Error('wasm worker: forwardBurst failed');
      const cpuMs = performance.now() - t0;
      scope.postMessage(
        { id, ok: true, tokensBuf: out.buffer, cpuMs, sparsity: x.shale_ffn_sparsity(), memBytes: x.memory.buffer.byteLength },
        [out.buffer],
      );
      return;
    }

    if (cmd === 'prefill') {
      if (!x) throw new Error('wasm worker: not ready');
      const t0 = performance.now();
      const toks = msg.tokens as Int32Array;
      const start = msg.start as number;
      const ptr = x.shale_alloc(toks.length * 4) >>> 0;
      if (!ptr) throw new Error('wasm worker: out of memory in prefill');
      new Int32Array(x.memory.buffer, ptr, toks.length).set(toks);
      const rc = x.shale_prefill(ptr, toks.length, start);
      x.shale_heap_release();
      if (rc !== 0) throw new Error('wasm worker: prefill out of range');
      const cpuMs = performance.now() - t0;
      scope.postMessage({ id, ok: true, cpuMs, sparsity: x.shale_ffn_sparsity(), memBytes: x.memory.buffer.byteLength });
      return;
    }

    if (cmd === 'profile') {
      if (!x || !cfg) throw new Error('wasm worker: not ready');
      const nL = cfg.nLayers;
      const approxWeights = nL * (2 * cfg.dModel * cfg.qDim + 2 * cfg.dModel * cfg.kvDim + 3 * cfg.dModel * cfg.dFf) + cfg.dModel * cfg.vocab;
      const reps = Math.max(1, Math.min(128, Math.round(60_000_000 / Math.max(1, approxWeights))));
      const ptr = x.shale_alloc((10 + Math.max(1, nL)) * 8) >>> 0;
      if (!ptr) throw new Error('wasm worker: out of memory in profile');
      x.shale_profile_step(msg.token as number, msg.pos as number, 0, nL, 1, 1, reps, ptr, ptr + 80);
      const cats = new Float64Array(x.memory.buffer, ptr, 10);
      const perLayer = Array.from(new Float64Array(x.memory.buffer, ptr + 80, nL));
      const counts = [1, nL * (2 + (cfg.subln ? 2 : 0)) + 1, nL * 3, nL, nL, nL, nL, nL, 1, 1];
      const byKind: ProfileResult['byKind'] = {};
      let total = 0;
      DECODE_PROF_KEYS.forEach((k, i) => {
        if (counts[i] > 0 || cats[i] > 0) byKind[k] = { ms: cats[i], count: counts[i] };
        total += cats[i];
      });
      x.shale_heap_release();
      const method = reps > 1 ? `cpu-wallclock(${reps}x)` : 'cpu-wallclock';
      const res: ProfileResult = { method, byKind, perLayer, totalMs: total, cpuMs: total, gpuMs: 0 };
      scope.postMessage({ id, ok: true, profile: res });
      return;
    }
  } catch (err) {
    scope.postMessage({ id, ok: false, error: (err as Error).message ?? String(err) });
  }
};
