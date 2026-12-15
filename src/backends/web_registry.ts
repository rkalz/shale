// Engine registry for the web backends (WebAssembly, WebGPU, Hybrid, WebNN CPU/GPU/NPU): the TypeScript counterpart of
// src/backends/backend.c. Supports both in-memory ArrayBuffers and range-streamed SilByteSource (>2 GiB 1.7B–3.2B+ models).
import { isSilByteSource, parseSil, readSilConfig, FLAG, QUANT_NAMES, type SilInput } from '../core/web_silicon_format.js';
import { WasmEngine } from './wasm/wasm_host.js';
import { WasmWorkerEngine } from './wasm/wasm_worker_host.js';
import { HybridEngine } from './web_hybrid/web_hybrid_engine.js';
import { WebGpuEngine } from './webgpu/webgpu_engine.js';
import { requestDevice } from './webgpu/webgpu_device.js';
import { WebNnEngine } from './webnn/webnn_engine.js';
import { requestWebNnContext } from './webnn/webnn_device.js';
import { Telemetry, silent } from '../runtime/web_telemetry.js';
import { isWebNnBackend, webNnDeviceType, type Engine, type Backend, type HybridSplit } from './web_backend.js';

const hookedDevices = new WeakSet<GPUDevice>();

export interface CreateEngineOptions {
  backend: Backend;
  sil: SilInput;
  wasm: BufferSource | WebAssembly.Module;
  /** Optional SharedArrayBuffer multi-worker WASM binary (`build/web/shale_mt.wasm`). */
  wasmMt?: BufferSource | null;
  /** Optional WASM thread pool count (`'auto'` or `1..16`). */
  threads?: number | 'auto';
  device?: GPUDevice | null;
  split?: HybridSplit;
  telemetry?: Telemetry;
  /** WGSL source (kernels/webgpu_infer.wgsl contents); required for webgpu/hybrid */
  kernels?: string;
  /** Run standalone WASM in a dedicated Web Worker when available in the browser (default true). */
  useWorker?: boolean;
  /** Detach `token_emb` into a compact table (FP16 above 64 MiB) so the caller can drop the full `.sil` buffer. */
  detachHostBuffer?: boolean;
  /** WebGPU KV cache precision (`'auto'`, `true` = FP16, `false` = FP32). */
  kvFp16?: boolean | 'auto';
  /** Optional WebGPU max storage buffer binding override (for row-chunked split-binding tests). */
  maxBindingBytes?: number;
}

export async function createEngine(o: CreateEngineOptions): Promise<Engine> {
  const tel = o.telemetry ?? silent;
  const silIn = o.sil;
  const c = isSilByteSource(silIn) ? await readSilConfig(silIn) : parseSil(silIn).cfg;
  tel.info(`loading model: ${c.nLayers} layers, d=${c.dModel}, heads=${c.nHeads}/${c.nKvHeads}, ff=${c.dFf}, vocab=${c.vocab}, quant=${QUANT_NAMES[c.quant]}, flags=0x${c.flags.toString(16)}`);
  tel.gauge('model.bytes', o.sil.byteLength);
  if (c.flags & FLAG.SILU) tel.debug('SwiGLU (external-model) FFN');
  const t0 = performance.now();
  let eng: Engine;
  if (o.backend === 'wasm') {
    const canWorker = o.useWorker !== false && typeof Worker !== 'undefined' && typeof document !== 'undefined';
    eng = canWorker
      ? await WasmWorkerEngine.create(o.wasm, o.sil, { wasmMt: o.wasmMt, threads: o.threads })
      : await WasmEngine.create(o.wasm, o.sil, { wasmMt: o.wasmMt, threads: o.threads });
  } else if (isWebNnBackend(o.backend)) {
    if (o.sil.byteLength > 2048 * 1024 * 1024 - 64 * 1024 * 1024) {
      throw new Error(`SKIP: model (${(o.sil.byteLength / 1048576).toFixed(0)} MB) exceeds WebNN graph constant cap; use WebGPU or Hybrid`);
    }
    const rawBuf = isSilByteSource(silIn) ? await silIn.sliceBytes(0, silIn.byteLength) : silIn;
    const model = parseSil(rawBuf);
    const devType = webNnDeviceType(o.backend);
    const ctx = await requestWebNnContext(devType);
    eng = await WebNnEngine.create(ctx, model, { deviceType: devType, detachHostBuffer: o.detachHostBuffer });
  } else {
    const device = o.device ?? await requestDevice();
    if (!hookedDevices.has(device)) {
      hookedDevices.add(device);
      device.addEventListener('uncapturederror', (e) => tel.error('WebGPU uncaptured error: ' + (e as GPUUncapturedErrorEvent).error.message));
      void device.lost.then((i) => tel.error('WebGPU device lost: ' + i.message));
    }
    if (o.backend === 'webgpu') {
      eng = await WebGpuEngine.create(device, o.sil, {
        kernels: o.kernels,
        detachHostBuffer: o.detachHostBuffer,
        kvFp16: o.kvFp16,
        maxBindingBytes: o.maxBindingBytes,
      });
    } else if (o.backend === 'hybrid') {
      eng = await HybridEngine.create(o.wasm, device, o.sil, {
        split: o.split,
        telemetry: tel,
        kernels: o.kernels,
        detachHostBuffer: o.detachHostBuffer,
        wasmMt: o.wasmMt,
        threads: o.threads,
        kvFp16: o.kvFp16,
      });
    } else {
      throw new Error('unknown backend ' + String(o.backend));
    }
  }
  const poolT = wasmPoolThreads(eng);
  tel.info(`engine ready: ${eng.name}${poolT > 1 ? ` (${poolT}T SharedArrayBuffer)` : ''} in ${(performance.now() - t0).toFixed(0)} ms`);
  if (eng instanceof WebGpuEngine) {
    await eng.warm();
    tel.gauge('host.emb_bytes', eng.tokEmbBytes);
  } else if (eng instanceof WebNnEngine) {
    await eng.warm();
    tel.gauge('host.emb_bytes', eng.tokEmb.byteLength);
  } else if (eng instanceof HybridEngine && !eng.warmedUp && eng.gpu) {
    await eng.gpu.warm();
  }
  if (eng instanceof HybridEngine) {
    tel.gauge('gpu.buffer_bytes', eng.gpu ? eng.gpu.gpuBytes : 0);
    tel.gauge('webnn.buffer_bytes', 0);
    tel.gauge('webnn.device_type', '');
    if (eng.gpu) tel.info('GPU dispatches per token', eng.gpu.opCounts());
  } else if (eng instanceof WebGpuEngine) {
    tel.gauge('gpu.buffer_bytes', eng.gpuBytes);
    tel.gauge('webnn.buffer_bytes', 0);
    tel.gauge('webnn.device_type', '');
    tel.info('GPU dispatches per token', eng.opCounts());
  } else if (eng instanceof WebNnEngine) {
    tel.gauge('gpu.buffer_bytes', 0);
    tel.gauge('webnn.buffer_bytes', eng.npuBytes);
    tel.gauge('webnn.device_type', eng.deviceType);
  } else {
    tel.gauge('gpu.buffer_bytes', 0);
    tel.gauge('webnn.buffer_bytes', 0);
    tel.gauge('webnn.device_type', '');
    tel.gauge('host.emb_bytes', 0);
  }
  return instrument(eng, tel);
}

function wasmMemoryBytes(eng: Engine): number {
  if (eng instanceof WasmWorkerEngine) return eng.memBytes;
  if (eng instanceof HybridEngine) return eng.wasm ? eng.wasm.memoryBytes() : 0;
  if (eng instanceof WasmEngine) return eng.memoryBytes();
  return 0;
}

function wasmPoolThreads(eng: Engine): number {
  if (eng instanceof WasmWorkerEngine) return eng.numThreads;
  if (eng instanceof WasmEngine) return eng.numThreads;
  if (eng instanceof HybridEngine) return eng.wasm ? eng.wasm.numThreads : 1;
  return 1;
}

function wasmThreadShares(eng: Engine): number[] {
  if (eng instanceof WasmWorkerEngine) return eng.lastWorkerShares;
  if (eng instanceof WasmEngine) return eng.consumeWorkerShares();
  if (eng instanceof HybridEngine && eng.wasm) return eng.wasm.consumeWorkerShares();
  return [1];
}

function gpuMemoryBytes(eng: Engine): number {
  if (eng instanceof HybridEngine) return eng.gpu ? eng.gpu.gpuBytes : 0;
  if (eng instanceof WebGpuEngine) return eng.gpuBytes;
  return 0;
}

function instrument(eng: Engine, tel: Telemetry): Engine {
  const fwd = eng.forward.bind(eng), pre = eng.prefill.bind(eng);
  const fwdGreedy = eng.forwardGreedy ? eng.forwardGreedy.bind(eng) : null;
  const fwdBurst = eng.forwardBurst ? eng.forwardBurst.bind(eng) : null;
  const isWorker = eng instanceof WasmWorkerEngine;
  const hasGpu = eng instanceof WebGpuEngine || eng instanceof HybridEngine;
  eng.tel = tel;
  tel.gauge('wasm.worker_active', isWorker ? 1 : 0);
  tel.gauge('wasm.pool_threads', wasmPoolThreads(eng));
  tel.gauge('wasm.memory_bytes', wasmMemoryBytes(eng));

  const syncWasmGauges = (): void => {
    const pt = wasmPoolThreads(eng);
    tel.gauge('wasm.pool_threads', pt);
    if (isWorker) tel.gauge('wasm.worker_cpu_ms', eng.lastCpuMs);
    if (pt > 1) tel.gauge('wasm.thread_shares', wasmThreadShares(eng).map((v) => v.toFixed(4)).join(','));
    tel.gauge('ffn.sparsity_pct', eng.ffnSparsity ? eng.ffnSparsity() : 0);
    tel.gauge('wasm.memory_bytes', wasmMemoryBytes(eng));
    if (hasGpu) tel.gauge('gpu.buffer_bytes', gpuMemoryBytes(eng));
  };

  eng.forward = async (token, pos) => {
    const s = performance.now();
    const r = await fwd(token, pos);
    const ms = performance.now() - s;
    tel.record('forward', ms); tel.token(ms);
    syncWasmGauges();
    tel.debug(`forward tok=${token} pos=${pos} -> ${r.token} (${ms.toFixed(2)} ms)`);
    return r;
  };
  if (fwdGreedy) {
    eng.forwardGreedy = async (token, pos, recent, repPenalty) => {
      const s = performance.now();
      const next = await fwdGreedy(token, pos, recent, repPenalty);
      const ms = performance.now() - s;
      tel.record('forward', ms); tel.token(ms);
      syncWasmGauges();
      tel.debug(`forwardGreedy tok=${token} pos=${pos} -> ${next} (${ms.toFixed(2)} ms)`);
      return next;
    };
  }
  if (fwdBurst) {
    eng.forwardBurst = async (token, startPos, steps) => {
      const s = performance.now();
      const toks = await fwdBurst(token, startPos, steps);
      const ms = performance.now() - s;
      const perTok = toks.length > 0 ? ms / toks.length : ms;
      for (let i = 0; i < toks.length; i++) { tel.record('forward', perTok); tel.token(perTok); }
      syncWasmGauges();
      return toks;
    };
  }
  eng.prefill = async (tokens, start = 0) => {
    const s = performance.now();
    await pre(tokens, start);
    const ms = performance.now() - s;
    tel.record('prefill', ms);
    syncWasmGauges();
    tel.info(`prefill ${tokens.length} tokens in ${ms.toFixed(1)} ms (${(1000 * tokens.length / ms).toFixed(1)} tok/s)`);
  };
  return eng;
}
