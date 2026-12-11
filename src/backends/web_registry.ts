// Engine registry for the web backends (WebAssembly, WebGPU, hybrid): the TypeScript counterpart of
// src/backends/backend.c. Only this file and the per-backend directories know which engines exist.
import { parseSil, FLAG, QUANT_NAMES } from '../core/web_silicon_format.js';
import { WasmEngine } from './wasm/wasm_host.js';
import { WasmWorkerEngine } from './wasm/wasm_worker_host.js';
import { HybridEngine } from './web_hybrid/web_hybrid_engine.js';
import { WebGpuEngine } from './webgpu/webgpu_engine.js';
import { requestDevice } from './webgpu/webgpu_device.js';
import { Telemetry, silent } from '../runtime/web_telemetry.js';
import type { Engine, Backend, HybridSplit } from './web_backend.js';

const hookedDevices = new WeakSet<GPUDevice>();

export interface CreateEngineOptions {
  backend: Backend;
  sil: ArrayBuffer;
  wasm: BufferSource | WebAssembly.Module;
  device?: GPUDevice | null;
  split?: HybridSplit;
  telemetry?: Telemetry;
  /** WGSL source (kernels/webgpu_infer.wgsl contents); required for webgpu/hybrid */
  kernels?: string;
  /** Run standalone WASM in a dedicated Web Worker when available in the browser (default true). */
  useWorker?: boolean;
}

export async function createEngine(o: CreateEngineOptions): Promise<Engine> {
  const tel = o.telemetry ?? silent;
  const model = parseSil(o.sil);
  const c = model.cfg;
  tel.info(`loading model: ${c.nLayers} layers, d=${c.dModel}, heads=${c.nHeads}/${c.nKvHeads}, ff=${c.dFf}, vocab=${c.vocab}, quant=${QUANT_NAMES[c.quant]}, flags=0x${c.flags.toString(16)}`);
  tel.gauge('model.bytes', o.sil.byteLength);
  if (c.flags & FLAG.SILU) tel.debug('SwiGLU (external-model) FFN');
  const t0 = performance.now();
  let eng: Engine;
  if (o.backend === 'wasm') {
    const canWorker = o.useWorker !== false && typeof Worker !== 'undefined' && typeof document !== 'undefined';
    eng = canWorker ? await WasmWorkerEngine.create(o.wasm, o.sil) : await WasmEngine.create(o.wasm, o.sil);
  } else {
    const device = o.device ?? await requestDevice();
    if (!hookedDevices.has(device)) {
      hookedDevices.add(device);
      device.addEventListener('uncapturederror', (e) => tel.error('WebGPU uncaptured error: ' + (e as GPUUncapturedErrorEvent).error.message));
      void device.lost.then((i) => tel.error('WebGPU device lost: ' + i.message));
    }
    if (o.backend === 'webgpu') eng = await WebGpuEngine.create(device, model, { kernels: o.kernels });
    else if (o.backend === 'hybrid') eng = await HybridEngine.create(o.wasm, device, o.sil, { split: o.split, telemetry: tel, kernels: o.kernels });
    else throw new Error('unknown backend ' + String(o.backend));
  }
  tel.info(`engine ready: ${eng.name} in ${(performance.now() - t0).toFixed(0)} ms`);
  if (eng instanceof WebGpuEngine) {
    await eng.forward(0, 0);
    eng.resetKv();
  } else if (eng instanceof HybridEngine) {
    // Warm up GPU compute pipelines directly without running slow CPU layers on the main thread
    await eng.gpu.forward(0, 0);
    eng.gpu.resetKv();
  }
  const gpu = eng instanceof HybridEngine ? eng.gpu : eng instanceof WebGpuEngine ? eng : null;
  if (gpu) { tel.gauge('gpu.buffer_bytes', gpu.gpuBytes); tel.info('GPU dispatches per token', gpu.opCounts()); }
  return instrument(eng, tel);
}

function wasmMemoryBytes(eng: Engine): number | null {
  if (eng instanceof WasmWorkerEngine) return eng.memBytes;
  const w = eng instanceof HybridEngine ? eng.wasm : eng instanceof WasmEngine ? eng : null;
  return w ? w.x.memory.buffer.byteLength : null;
}

function instrument(eng: Engine, tel: Telemetry): Engine {
  const fwd = eng.forward.bind(eng), pre = eng.prefill.bind(eng);
  const isWorker = eng instanceof WasmWorkerEngine;
  eng.tel = tel;
  tel.gauge('wasm.worker_active', isWorker ? 1 : 0);
  const wm = wasmMemoryBytes(eng);
  if (wm !== null) tel.gauge('wasm.memory_bytes', wm);
  eng.forward = async (token, pos) => {
    const s = performance.now();
    const r = await fwd(token, pos);
    const ms = performance.now() - s;
    tel.record('forward', ms); tel.token(ms);
    if (isWorker) tel.gauge('wasm.worker_cpu_ms', eng.lastCpuMs);
    tel.gauge('ffn.sparsity_pct', eng.ffnSparsity ? eng.ffnSparsity() : 0);
    const m = wasmMemoryBytes(eng); if (m !== null) tel.gauge('wasm.memory_bytes', m);
    tel.debug(`forward tok=${token} pos=${pos} -> ${r.token} (${ms.toFixed(2)} ms)`);
    return r;
  };
  eng.prefill = async (tokens, start = 0) => {
    const s = performance.now();
    await pre(tokens, start);
    const ms = performance.now() - s;
    tel.record('prefill', ms);
    if (isWorker) tel.gauge('wasm.worker_cpu_ms', eng.lastCpuMs);
    tel.info(`prefill ${tokens.length} tokens in ${ms.toFixed(1)} ms (${(1000 * tokens.length / ms).toFixed(1)} tok/s)`);
  };
  return eng;
}
