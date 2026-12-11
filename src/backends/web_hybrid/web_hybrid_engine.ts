// Hybrid engine: transformer layers are dispatched between WebGPU and WASM (CPU) at runtime.
//
// Layers [0, s) run on the GPU, layers [s, N) (+ lm_head) on the CPU, so a token crosses the device
// boundary at most once (hidden state, plus V0 for value-residual models). Both devices hold weights
// and a KV cache for every layer; when `s` changes, the KV rows of the layers that change owner are
// migrated, so any split can be used at any time. s = N runs everything (incl. lm_head) on the GPU and
// s = 0 everything on the CPU, i.e. hybrid degrades gracefully to either pure backend.
//
// Split modes:  'auto'  - a load balancer measures both devices and re-picks s as conditions change
//               number  - fixed split           number[] - deterministic per-position schedule (tests)
import { parseSil, softcapAndArgmax, type SilConfig, type SilModel } from '../../core/web_silicon_format.js';
import { WasmEngine } from '../wasm/wasm_host.js';
import { WebGpuEngine } from '../webgpu/webgpu_engine.js';
import { Telemetry, silent } from '../../runtime/web_telemetry.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type HybridSplit, type ProfileResult } from '../web_backend.js';

interface GpuSample { n: number; ms: number }

/** Online cost model + split chooser. Times are measured, never assumed. */
export class LoadBalancer {
  private gpu: GpuSample[] = [];
  private gpuFullMs = NaN;      // EMA: whole token on GPU incl. lm_head + logits readback
  private bC = NaN;             // EMA: CPU ms per layer
  private hC = NaN;             // EMA: CPU lm_head ms
  private steps = 0;
  private sinceDecision = 0;
  private lastProbe = 0;
  readonly calibrationSteps = 9;

  constructor(private nLayers: number, private rebalanceEvery = 8, private probeEvery = 48) {}

  observeGpu(n: number, ms: number, withHead: boolean): void {
    if (withHead && n === this.nLayers) this.gpuFullMs = Number.isNaN(this.gpuFullMs) ? ms : this.gpuFullMs * 0.8 + ms * 0.2;
    else { this.gpu.push({ n, ms }); if (this.gpu.length > 48) this.gpu.shift(); }
  }
  observeCpu(m: number, layersMs: number, headMs: number | null): void {
    if (m > 0) { const v = layersMs / m; this.bC = Number.isNaN(this.bC) ? v : this.bC * 0.8 + v * 0.2; }
    if (headMs !== null) this.hC = Number.isNaN(this.hC) ? headMs : this.hC * 0.8 + headMs * 0.2;
  }
  /** GPU segment time ≈ a + b·n (fixed submit/readback latency + per-layer cost), least squares over recent samples. */
  private gpuModel(): { a: number; b: number } | null {
    const s = this.gpu;
    if (!s.length) return null;
    const distinct = new Set(s.map((x) => x.n)).size;
    if (distinct < 2) { const m = s[s.length - 1]; return { a: 0, b: m.ms / m.n }; }
    const n = s.length, sx = s.reduce((t, x) => t + x.n, 0), sy = s.reduce((t, x) => t + x.ms, 0);
    const sxx = s.reduce((t, x) => t + x.n * x.n, 0), sxy = s.reduce((t, x) => t + x.n * x.ms, 0);
    const den = n * sxx - sx * sx;
    let b = (n * sxy - sx * sy) / den, a = (sy - b * sx) / n;
    if (b <= 0) { b = sy / sx; a = 0; }
    return { a: Math.max(0, a), b };
  }
  get ready(): boolean { return !Number.isNaN(this.bC) && this.gpuModel() !== null; }
  /** Predicted ms per token for split s. */
  predict(s: number, head: boolean): number {
    const N = this.nLayers, g = this.gpuModel();
    if (!g || Number.isNaN(this.bC)) return NaN;
    const hC = Number.isNaN(this.hC) ? 0 : this.hC;
    if (s === 0) return N * this.bC + (head ? hC : 0);
    const gpu = g.a + g.b * s;
    if (s === N) return head ? (Number.isNaN(this.gpuFullMs) ? gpu + hC : this.gpuFullMs) : gpu;
    return gpu + (N - s) * this.bC + (head ? hC : 0);
  }
  describe(): string {
    const g = this.gpuModel();
    return `gpu ${g ? g.a.toFixed(2) + '+' + g.b.toFixed(3) + '·n' : '?'} ms, cpu ${Number.isNaN(this.bC) ? '?' : this.bC.toFixed(3)} ms/layer`;
  }

  /** Choose the split for the next step. */
  pick(cur: number, head: boolean): { split: number; reason: string } {
    const N = this.nLayers, mid = Math.floor(N / 2);
    const i = this.steps++;
    if (i < this.calibrationSteps) return { split: [mid, N, 0][i % 3], reason: 'calibrate' };
    this.sinceDecision++;
    if (i - this.lastProbe >= this.probeEvery) {
      this.lastProbe = i;
      const cand = [0, N, mid, Math.max(1, cur - 2), Math.min(N - 1, cur + 2)].filter((x) => x !== cur);
      return { split: cand[(i / this.probeEvery) % cand.length | 0], reason: 'probe' };
    }
    if (this.sinceDecision < this.rebalanceEvery || !this.ready) return { split: cur, reason: 'hold' };
    this.sinceDecision = 0;
    let best = cur, bestMs = this.predict(cur, head);
    for (let s = 0; s <= N; s++) {
      const p = this.predict(s, head);
      if (Number.isFinite(p) && p < bestMs * 0.95) { best = s; bestMs = p; }
    }
    return { split: best, reason: best === cur ? 'hold' : 'rebalance' };
  }
}

export class HybridEngine implements Engine {
  name = '';
  cfg!: SilConfig;
  /** current number of layers on the GPU */
  split = 0;
  gpu!: WebGpuEngine;
  wasm!: WasmEngine;
  tel: Telemetry = silent;
  readonly splitHistogram = new Map<number, number>();
  switches = 0;
  private model!: SilModel;
  private mode: 'auto' | 'fixed' | 'schedule' = 'auto';
  private fixed = 0;
  private schedule: number[] = [];
  private balancer!: LoadBalancer;
  private last: Record<string, { ms: number; count: number }> = {};

  static async create(wasmModule: BufferSource | WebAssembly.Module, device: GPUDevice, sil: ArrayBuffer,
                      opts: { split?: HybridSplit; telemetry?: Telemetry; kernels?: string } = {}): Promise<HybridEngine> {
    const model = parseSil(sil);
    const n = model.cfg.nLayers;
    const spec = opts.split ?? 'auto';
    const self = new HybridEngine();
    if (Array.isArray(spec)) {
      if (!spec.length || spec.some((s) => !(s >= 0 && s <= n))) throw new Error(`hybrid schedule entries must be in 0..${n}`);
      self.mode = 'schedule'; self.schedule = spec;
    } else if (spec === 'auto') self.mode = 'auto';
    else {
      if (!(spec >= 0 && spec <= n)) throw new Error(`hybrid split must be in 0..${n} (got ${spec})`);
      self.mode = 'fixed'; self.fixed = spec;
    }
    self.tel = opts.telemetry ?? silent;
    self.model = model; self.cfg = model.cfg;
    self.balancer = new LoadBalancer(n);
    self.split = self.mode === 'fixed' ? self.fixed : self.mode === 'schedule' ? self.schedule[0] : Math.floor(n / 2);
    self.name = self.mode === 'auto' ? 'hybrid(auto)' : self.mode === 'fixed' ? `hybrid(gpu 0-${self.fixed - 1} | wasm ${self.fixed}-${n - 1})` : 'hybrid(schedule)';
    // every layer lives on both devices so any split is available at any time
    self.gpu = await WebGpuEngine.create(device, model, { nLayers: n, head: true, kernels: opts.kernels });
    self.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: 0 });
    return self;
  }

  resetKv(): void { this.gpu.resetKv(); this.wasm.resetKv(); }
  destroy(): void { this.gpu.destroy(); }
  ffnSparsity(): number { return this.wasm.ffnSparsity(); }
  schedulerStats(): { mode: string; split: number; switches: number; histogram: Record<number, number>; model: string } {
    return { mode: this.mode, split: this.split, switches: this.switches, histogram: Object.fromEntries(this.splitHistogram), model: this.balancer.describe() };
  }

  private embed(token: number): Float32Array {
    const c = this.cfg; if (token < 0 || token >= c.vocab) token = 0;
    return this.model.tokEmb.subarray(token * c.dModel, (token + 1) * c.dModel);
  }

  /** Move KV rows [0, pos) of the layers that change owner when the split goes from `from` to `to`. */
  private async migrate(from: number, to: number, pos: number): Promise<void> {
    if (pos <= 0 || from === to) return;
    const t0 = performance.now();
    const lo = Math.min(from, to), hi = Math.max(from, to);
    for (let l = lo; l < hi; l++) {
      if (to > from) { // CPU -> GPU
        const k = this.wasm.readKv('k', l, pos), v = this.wasm.readKv('v', l, pos);
        this.gpu.writeKv(l, k, v, pos);
      } else {         // GPU -> CPU
        const kv = await this.gpu.readKv(l, pos);
        this.wasm.writeKv('k', l, kv.k, pos); this.wasm.writeKv('v', l, kv.v, pos);
      }
    }
    const ms = performance.now() - t0;
    this.tel.record('hybrid.migrate', ms);
    this.tel.debug(`migrated KV of layers ${lo}..${hi - 1} (${to > from ? 'cpu→gpu' : 'gpu→cpu'}, ${pos} positions) in ${ms.toFixed(2)} ms`);
  }

  private choose(pos: number, head: boolean): number {
    const N = this.cfg.nLayers;
    if (this.mode === 'fixed') return this.fixed;
    if (this.mode === 'schedule') return this.schedule[pos % this.schedule.length];
    const d = this.balancer.pick(this.split, head);
    if (d.split !== this.split && d.reason !== 'calibrate') {
      const cur = this.balancer.predict(this.split, head), nxt = this.balancer.predict(d.split, head);
      this.tel.info(`${d.reason}: split ${this.split}→${d.split}/${N}` + (Number.isFinite(cur) && Number.isFinite(nxt) ? ` (predicted ${cur.toFixed(2)}→${nxt.toFixed(2)} ms/token; ${this.balancer.describe()})` : ''));
    }
    return d.split;
  }

  private async step(token: number, pos: number, needHead: boolean): Promise<ForwardResult | null> {
    const N = this.cfg.nLayers, c = this.cfg, tel = this.tel;
    const s = this.choose(pos, needHead);
    if (s !== this.split) { await this.migrate(this.split, s, pos); this.split = s; this.switches++; }
    this.splitHistogram.set(s, (this.splitHistogram.get(s) ?? 0) + 1);
    tel.gauge('hybrid.split', s);
    const sample = this.mode === 'auto';
    this.last = {};
    let x = this.embed(token), v0: Float32Array | null = null;

    if (s > 0) {
      const head = s === N && needHead;
      const t0 = performance.now();
      const r = await this.gpu.runSegment({ x, pos, l0: 0, l1: s, head, read: s < N || head, wait: sample });
      const ms = performance.now() - t0;
      tel.record('hybrid.gpu', ms); this.last['gpu.segment'] = { ms, count: s };
      if (sample) this.balancer.observeGpu(s, ms, head);
      if (head) {
        const logits = r.logits!;
        return { token: softcapAndArgmax(logits, c), logits };
      }
      if (s === N) return null;
      x = r.x!; v0 = r.v0 ?? null;
    }
    // CPU: layers [s, N) (+ lm_head). Slice large models across frames on browser main thread so UI never stalls.
    this.wasm.setHidden(x, v0);
    let layersMs = 0;
    const inBrowserMain = typeof document !== 'undefined';
    if (inBrowserMain && c.dModel >= 768 && N - s > 2) {
      let frameStart = performance.now();
      for (let l = s; l < N; l += 2) {
        const end = Math.min(N, l + 2);
        const ts = performance.now();
        this.wasm.runLayers(pos, l, end);
        layersMs += performance.now() - ts;
        if (end < N && performance.now() - frameStart >= 18) {
          await new Promise((res) => setTimeout(res, 0));
          frameStart = performance.now();
        }
      }
    } else {
      const t1 = performance.now();
      this.wasm.runLayers(pos, s, N);
      layersMs = performance.now() - t1;
    }
    tel.record('hybrid.cpu_layers', layersMs); this.last['wasm.layers'] = { ms: layersMs, count: N - s };
    let res: ForwardResult | null = null, headMs: number | null = null;
    if (needHead) {
      const t2 = performance.now();
      res = this.wasm.head();
      headMs = performance.now() - t2;
      tel.record('hybrid.cpu_head', headMs); this.last['wasm.head'] = { ms: headMs, count: 1 };
    }
    if (sample) this.balancer.observeCpu(N - s, layersMs, headMs);
    return res;
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    const r = await this.step(token, pos, true);
    if (!r) throw new Error('hybrid: forward produced no logits');
    return r;
  }
  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    if (start + tokens.length > this.cfg.maxSeq) throw new Error('prefill beyond max_seq_len');
    for (let i = 0; i < tokens.length; i++) await this.step(tokens[i], start + i, false);
    await this.gpu.idle();
  }

  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    const N = this.cfg.nLayers, s = this.split;
    if (s === 0) {
      const w = await this.wasm.profileToken(token, pos);
      return { ...w, split: 0 };
    }
    if (s === N) {
      const g = await this.gpu.profileToken(token, pos);
      return { ...g, split: N };
    }
    const g = await this.gpu.profileSegment({ x: this.embed(token), pos, l0: 0, l1: s, head: false });
    const h = await this.gpu.readHidden();
    this.wasm.setHidden(h.x, h.v0);
    const w = await this.wasm.profileSegment(token, pos, s, N, false, true);
    const byKind: ProfileResult['byKind'] = {};
    for (const k of DECODE_PROF_KEYS) {
      const gm = g.byKind[k]?.ms ?? 0, gc = g.byKind[k]?.count ?? 0;
      const wm = w.byKind[k]?.ms ?? 0, wc = w.byKind[k]?.count ?? 0;
      byKind[k] = { ms: gm + wm, count: gc + wc };
    }
    const gpuMs = g.gpuMs ?? g.totalMs;
    const cpuMs = (g.cpuMs ?? 0) + (w.cpuMs ?? w.totalMs);
    return {
      method: `${g.method}+${w.method}`,
      byKind,
      perLayer: [...g.perLayer, ...w.perLayer],
      totalMs: g.totalMs + w.totalMs,
      gpuMs,
      cpuMs,
      split: s,
    };
  }
}

