// Hybrid engine: layers [0, split) on WebGPU, layers [split, N) + lm_head on WASM.
// Only the hidden state (d_model floats, plus V0 for value-residual models) crosses per token.
import { parseSil, type SilConfig, type SilModel } from '../../core/web_silicon_format.js';
import { WasmEngine } from '../wasm/wasm_host.js';
import { WebGpuEngine } from '../webgpu/webgpu_engine.js';
import { Telemetry, silent } from '../../runtime/web_telemetry.js';
import type { Engine, ForwardResult, ProfileResult } from '../web_backend.js';

export class HybridEngine implements Engine {
  name = '';
  cfg!: SilConfig;
  split = 0;
  gpu!: WebGpuEngine;
  wasm!: WasmEngine;
  private model!: SilModel;
  tel: Telemetry = silent;

  static async create(wasmModule: BufferSource | WebAssembly.Module, device: GPUDevice, sil: ArrayBuffer,
                      opts: { split?: number; telemetry?: Telemetry; kernels?: string } = {}): Promise<HybridEngine> {
    const model = parseSil(sil);
    const n = model.cfg.nLayers;
    const split = opts.split ?? Math.floor(n / 2);
    if (!(split > 0 && split < n)) throw new Error(`hybrid split must be in 1..${n - 1} (got ${split})`);
    const self = new HybridEngine();
    self.tel = opts.telemetry ?? silent;
    self.model = model; self.cfg = model.cfg; self.split = split;
    self.name = `hybrid(gpu 0-${split - 1} | wasm ${split}-${n - 1})`;
    self.gpu = await WebGpuEngine.create(device, model, { nLayers: split, head: false, kernels: opts.kernels });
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
  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    const g = await this.gpu.profileToken(token, pos);
    const x = await this.gpu.readHidden();
    this.wasm.setHidden(x.x, x.v0);
    const w = await this.wasm.profileFromHidden(pos);
    const byKind: ProfileResult['byKind'] = {};
    for (const [k, v] of Object.entries(g.byKind)) byKind['gpu.' + k] = v;
    for (const [k, v] of Object.entries(w.byKind)) byKind['wasm.' + k] = v;
    return { method: `${g.method}+${w.method}`, byKind, perLayer: [...g.perLayer, ...w.perLayer], totalMs: g.totalMs + w.totalMs };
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
