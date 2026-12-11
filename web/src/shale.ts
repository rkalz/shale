// Shale web runtime: one interface over three execution modes.
//   'wasm'    - everything on the CPU in WebAssembly
//   'webgpu'  - every transformer layer + lm_head as WGSL compute
//   'hybrid'  - layers [0, split) on WebGPU, layers [split, N) + lm_head on WASM
import { parseSil, FLAG, QUANT_NAMES, type SilConfig, type SilModel } from './shale_format.js';
import { WasmEngine } from './shale_wasm.js';
import { WebGpuEngine } from './shale_webgpu.js';
import { Telemetry, silent } from './shale_telemetry.js';
import type { Engine, ForwardResult } from './engine.js';

export { Telemetry, parseSil };
export type { Engine, ForwardResult, SilConfig };

export type Backend = 'wasm' | 'webgpu' | 'hybrid';

export class HybridEngine implements Engine {
  name = '';
  cfg!: SilConfig;
  split = 0;
  gpu!: WebGpuEngine;
  wasm!: WasmEngine;
  private model!: SilModel;
  tel: Telemetry = silent;

  static async create(wasmModule: BufferSource | WebAssembly.Module, device: GPUDevice, sil: ArrayBuffer,
                      opts: { split?: number; telemetry?: Telemetry } = {}): Promise<HybridEngine> {
    const model = parseSil(sil);
    const n = model.cfg.nLayers;
    const split = opts.split ?? Math.floor(n / 2);
    if (!(split > 0 && split < n)) throw new Error(`hybrid split must be in 1..${n - 1} (got ${split})`);
    const self = new HybridEngine();
    self.tel = opts.telemetry ?? silent;
    self.model = model; self.cfg = model.cfg; self.split = split;
    self.name = `hybrid(gpu 0-${split - 1} | wasm ${split}-${n - 1})`;
    self.gpu = await WebGpuEngine.create(device, model, { nLayers: split, head: false });
    self.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: split });
    return self;
  }
  resetKv(): void { this.gpu.resetKv(); this.wasm.resetKv(); }
  ffnSparsity(): number { return this.wasm.ffnSparsity(); }
  private embed(token: number): Float32Array {
    const c = this.cfg; if (token < 0 || token >= c.vocab) token = 0;
    return this.model.tokEmb.subarray(token * c.dModel, (token + 1) * c.dModel);
  }
  private async layers(token: number, pos: number): Promise<void> {
    const tel = this.tel;
    const g = await tel.time('hybrid.gpu_layers', () => this.gpu.runLayers(this.embed(token), pos));
    tel.timeSync('hybrid.handoff', () => this.wasm.setHidden(g.x, g.v0));
    tel.timeSync('hybrid.wasm_layers', () => this.wasm.runLayers(pos, this.split, this.cfg.nLayers));
  }
  async forward(token: number, pos: number): Promise<ForwardResult> {
    await this.layers(token, pos);
    return this.tel.timeSync('hybrid.wasm_head', () => this.wasm.head());
  }
  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    if (start + tokens.length > this.cfg.maxSeq) throw new Error('prefill beyond max_seq_len');
    for (let i = 0; i < tokens.length; i++) await this.layers(tokens[i], start + i);
  }
}

export interface WebGpuInfo {
  vendor?: string; architecture?: string; device?: string; description?: string;
  features: string[]; limits: Record<string, number>;
}

/** Snapshot of what this browser's WebGPU offers (for the UI / bug reports). */
export async function describeWebGpu(): Promise<WebGpuInfo | null> {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) return null;
  const info = adapter.info;
  return {
    vendor: info?.vendor, architecture: info?.architecture, device: info?.device, description: info?.description,
    features: [...adapter.features],
    limits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupSizeX: adapter.limits.maxComputeWorkgroupSizeX,
    },
  };
}

export async function requestDevice(): Promise<GPUDevice> {
  if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('WebGPU is not available in this environment');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter found');
  const l = adapter.limits;
  return adapter.requestDevice({ requiredLimits: {
    maxStorageBufferBindingSize: l.maxStorageBufferBindingSize, maxBufferSize: l.maxBufferSize } });
}

export interface CreateEngineOptions {
  backend: Backend;
  sil: ArrayBuffer;
  wasm: BufferSource | WebAssembly.Module;
  device?: GPUDevice | null;
  split?: number;
  telemetry?: Telemetry;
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
    eng = await WasmEngine.create(o.wasm, o.sil);
  } else {
    const device = o.device ?? await requestDevice();
    device.addEventListener('uncapturederror', (e) => tel.error('WebGPU uncaptured error: ' + (e as GPUUncapturedErrorEvent).error.message));
    void device.lost.then((i) => tel.error('WebGPU device lost: ' + i.message));
    if (o.backend === 'webgpu') eng = await WebGpuEngine.create(device, model);
    else if (o.backend === 'hybrid') eng = await HybridEngine.create(o.wasm, device, o.sil, { split: o.split, telemetry: tel });
    else throw new Error('unknown backend ' + String(o.backend));
  }
  tel.info(`engine ready: ${eng.name} in ${(performance.now() - t0).toFixed(0)} ms`);
  const gpu = eng instanceof HybridEngine ? eng.gpu : eng instanceof WebGpuEngine ? eng : null;
  if (gpu) { tel.gauge('gpu.buffer_bytes', gpu.gpuBytes); tel.info('GPU dispatches per token', gpu.opCounts()); }
  return instrument(eng, tel);
}

function wasmMemoryBytes(eng: Engine): number | null {
  const w = eng instanceof HybridEngine ? eng.wasm : eng instanceof WasmEngine ? eng : null;
  return w ? w.x.memory.buffer.byteLength : null;
}

function instrument(eng: Engine, tel: Telemetry): Engine {
  const fwd = eng.forward.bind(eng), pre = eng.prefill.bind(eng);
  eng.tel = tel;
  const wm = wasmMemoryBytes(eng);
  if (wm !== null) tel.gauge('wasm.memory_bytes', wm);
  eng.forward = async (token, pos) => {
    const s = performance.now();
    const r = await fwd(token, pos);
    const ms = performance.now() - s;
    tel.record('forward', ms); tel.token(ms);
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
    tel.info(`prefill ${tokens.length} tokens in ${ms.toFixed(1)} ms (${(1000 * tokens.length / ms).toFixed(1)} tok/s)`);
  };
  return eng;
}

export interface GenerateOptions { maxNew?: number; temperature?: number; topK?: number; eos?: number | null; signal?: AbortSignal }
export interface GeneratedToken { token: number; logits: Float32Array; pos: number }

/** Greedy (temperature 0) or sampled generation. Yields each generated token. */
export async function* generate(eng: Engine, prompt: number[], opts: GenerateOptions = {}): AsyncGenerator<GeneratedToken> {
  const { maxNew = 64, temperature = 0, topK = 0, eos = null, signal } = opts;
  const c = eng.cfg;
  if (!prompt.length) throw new Error('empty prompt');
  eng.resetKv();
  if (prompt.length > 1) await eng.prefill(prompt.slice(0, -1), 0);
  let tok = prompt[prompt.length - 1], pos = prompt.length - 1;
  for (let i = 0; i < maxNew && pos < c.maxSeq; i++) {
    if (signal?.aborted) return;
    const r = await eng.forward(tok, pos);
    const next = temperature > 0 ? sample(r.logits, temperature, topK) : r.token;
    yield { token: next, logits: r.logits, pos };
    if (eos !== null && next === eos) return;
    tok = next; pos++;
  }
}

function sample(logits: Float32Array, temp: number, topK: number): number {
  const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  const n = topK > 0 ? Math.min(topK, idx.length) : idx.length;
  const mx = logits[idx[0]];
  let sum = 0; const p = new Float64Array(n);
  for (let i = 0; i < n; i++) { p[i] = Math.exp((logits[idx[i]] - mx) / temp); sum += p[i]; }
  let r = Math.random() * sum;
  for (let i = 0; i < n; i++) { r -= p[i]; if (r <= 0) return idx[i]; }
  return idx[0];
}
