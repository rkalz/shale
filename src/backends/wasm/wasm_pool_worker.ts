// Persistent helper worker (tid = 1 .. N-1) for the SharedArrayBuffer WASM SIMD128 thread pool.
// Compatible with both Browser module Web Workers and Node.js `node:worker_threads` (no static node:* imports).

interface HelperInitMsg {
  wasm: WebAssembly.Module | ArrayBuffer;
  memory: WebAssembly.Memory;
  tid: number;
  stackTop: number;
}

interface MtExports {
  __stack_pointer: WebAssembly.Global;
  shale_worker_loop(tid: number): void;
}

async function startHelper(msg: HelperInitMsg, reply: (m: unknown) => void): Promise<void> {
  try {
    const imports = {
      env: {
        memory: msg.memory,
        expf: (v: number) => Math.fround(Math.exp(v)),
        tanhf: (v: number) => Math.fround(Math.tanh(v)),
        powf: (a: number, b: number) => Math.fround(Math.pow(a, b)),
        sinf: (v: number) => Math.fround(Math.sin(v)),
        cosf: (v: number) => Math.fround(Math.cos(v)),
        now_ms: () => performance.now(),
      },
    };
    const mod = msg.wasm instanceof WebAssembly.Module ? msg.wasm : await WebAssembly.compile(msg.wasm);
    const inst = await WebAssembly.instantiate(mod, imports);
    const ex = inst.exports as unknown as MtExports;
    ex.__stack_pointer.value = msg.stackTop | 0;
    reply({ ok: true, tid: msg.tid });
    setTimeout(() => {
      try {
        ex.shale_worker_loop(msg.tid);
      } catch {
        // Ignore termination interrupt during model switch / engine destroy
      }
    }, 0);
  } catch (err) {
    reply({ ok: false, tid: msg.tid, error: (err as Error).message ?? String(err) });
  }
}

const isBrowserWorker = typeof self !== 'undefined' && typeof (self as unknown as { postMessage?: unknown }).postMessage === 'function';

if (isBrowserWorker) {
  const bScope = self as unknown as {
    onmessage: ((ev: MessageEvent) => void) | null;
    postMessage: (m: unknown) => void;
  };
  bScope.onmessage = (ev: MessageEvent) => {
    bScope.onmessage = null;
    void startHelper(ev.data as HelperInitMsg, (m) => bScope.postMessage(m));
  };
} else {
  const nodeModName = 'node:worker_threads';
  void import(nodeModName).then((wt: { parentPort?: { once(ev: string, fn: (d: unknown) => void): void; postMessage(m: unknown): void } | null }) => {
    const port = wt.parentPort;
    if (!port) return;
    port.once('message', (data: unknown) => {
      void startHelper(data as HelperInitMsg, (m) => port.postMessage(m));
    });
  });
}
