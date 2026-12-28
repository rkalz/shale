// Hybrid engine: zero-regret WebGPU + WASM runtime with load-time micro-calibration,
// concurrent 2-stage GPU+CPU pipelined prefill, single-submit batched KV migration,
// direct endpoint fast-paths (s = 0 and s = N), and >2 GiB SilByteSource layer-by-layer streaming.
import {
  isSilByteSource, parseSil, readSilConfig, softcapAndArgmax, TokenEmbedTable,
  type SilConfig, type SilInput,
} from '../../core/web_silicon_format.js';
import { WasmEngine } from '../wasm/wasm_host.js';
import { WebGpuEngine } from '../webgpu/webgpu_engine.js';
import { Telemetry, silent } from '../../runtime/web_telemetry.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type HybridSplit, type ProfileResult } from '../web_backend.js';
import {
  LoadBalancer, modelStreamedBytesFromCfg, type HybridResidency, type PrefillMode,
} from './web_hybrid_balancer.js';
import {
  calibrateHybrid, migrateHybridKvSlice, runHybridPrefill,
} from './web_hybrid_ops.js';

export { LoadBalancer, type HybridResidency, type PrefillMode };

export class HybridEngine implements Engine {
  name = '';
  cfg!: SilConfig;
  split = 0;
  gpu: WebGpuEngine | null = null;
  wasm: WasmEngine | null = null;
  embTable!: TokenEmbedTable;
  residency: HybridResidency = 'dual';
  tel: Telemetry = silent;
  warmedUp = false;
  readonly splitHistogram = new Map<number, number>();
  switches = 0;
  balancer!: LoadBalancer;
  private mode: 'auto' | 'fixed' | 'schedule' = 'auto';
  private fixed = 0;
  private schedule: number[] = [];

  get tokEmbBytes(): number {
    return this.embTable.byteLength;
  }

  static async create(
    wasmModule: BufferSource | WebAssembly.Module,
    device: GPUDevice,
    sil: SilInput,
    opts: {
      split?: HybridSplit;
      telemetry?: Telemetry;
      kernels?: string;
      detachHostBuffer?: boolean;
      wasmMt?: BufferSource | null;
      threads?: number | 'auto';
      kvFp16?: boolean | 'auto';
    } = {},
  ): Promise<HybridEngine> {
    const isSource = isSilByteSource(sil);
    const parsedModel = isSource ? null : parseSil(sil);
    const cfg = parsedModel ? parsedModel.cfg : await readSilConfig(sil);
    const n = cfg.nLayers;
    const spec = opts.split ?? 'auto';
    const self = new HybridEngine();
    if (Array.isArray(spec)) {
      if (!spec.length || spec.some((s) => !(s >= 0 && s <= n))) throw new Error(`hybrid schedule entries must be in 0..${n}`);
      self.mode = 'schedule';
      self.schedule = spec;
    } else if (spec === 'auto') {
      self.mode = 'auto';
    } else {
      if (!(spec >= 0 && spec <= n)) throw new Error(`hybrid split must be in 0..${n} (got ${spec})`);
      self.mode = 'fixed';
      self.fixed = spec;
    }
    self.tel = opts.telemetry ?? silent;
    self.cfg = cfg;
    self.embTable = parsedModel
      ? new TokenEmbedTable(cfg.vocab, cfg.dModel, parsedModel.tokEmb)
      : await TokenEmbedTable.fromSource(sil as Exclude<SilInput, ArrayBuffer>, cfg);
    self.balancer = new LoadBalancer(n);
    const streamed = modelStreamedBytesFromCfg(cfg);
    const gpuInput = parsedModel ?? sil;

    if (self.mode === 'auto') {
      self.gpu = await WebGpuEngine.create(device, gpuInput, {
        nLayers: n, head: true, kernels: opts.kernels, tokEmb: self.embTable, kvFp16: opts.kvFp16,
      });
      await calibrateHybrid(self, wasmModule, sil, streamed, opts);
      self.split = self.balancer.decodeSplit;
    } else if (self.mode === 'fixed') {
      const s = self.fixed;
      if (s === n) {
        self.gpu = await WebGpuEngine.create(device, gpuInput, {
          nLayers: n, head: true, kernels: opts.kernels, tokEmb: self.embTable, kvFp16: opts.kvFp16,
        });
        await self.gpu.warm();
        self.wasm = null;
        self.residency = 'gpu-only';
        self.balancer.setBounds(n, n, 'gpu-only');
      } else if (s === 0) {
        self.gpu = null;
        self.wasm = await WasmEngine.create(wasmModule, sil, {
          firstLayer: 0, lastLayer: n, includeEmb: true, includeHead: true, wasmMt: opts.wasmMt, threads: opts.threads,
        });
        self.residency = 'wasm-only';
        self.balancer.setBounds(0, 0, 'wasm-only');
      } else {
        self.gpu = await WebGpuEngine.create(device, gpuInput, {
          nLayers: s, head: false, kernels: opts.kernels, tokEmb: self.embTable, kvFp16: opts.kvFp16,
        });
        self.wasm = await WasmEngine.create(wasmModule, sil, {
          firstLayer: s, lastLayer: n, includeEmb: false, includeHead: true, wasmMt: opts.wasmMt, threads: opts.threads,
        });
        await self.gpu.warm();
        self.residency = 'partitioned';
        self.balancer.setBounds(s, s, `part[0..${s}|${s}..${n})`);
      }
      self.warmedUp = true;
      self.split = s;
    } else {
      const minS = Math.min(...self.schedule);
      const maxS = Math.max(...self.schedule);
      if (maxS > 0) {
        self.gpu = await WebGpuEngine.create(device, gpuInput, {
          nLayers: maxS,
          head: self.schedule.includes(n),
          kernels: opts.kernels,
          tokEmb: self.embTable,
          kvFp16: opts.kvFp16,
        });
        await self.gpu.warm();
      }
      if (minS < n) {
        self.wasm = await WasmEngine.create(wasmModule, sil, {
          firstLayer: minS,
          lastLayer: n,
          includeEmb: minS === 0,
          includeHead: true,
        });
      }
      self.warmedUp = true;
      self.split = self.schedule[0];
      self.residency = minS === n ? 'gpu-only' : maxS === 0 ? 'wasm-only' : minS > 0 ? 'sliced-pipe' : 'dual';
      self.balancer.setBounds(minS, maxS, self.residency);
    }

    if (opts.detachHostBuffer) self.detachHostBuffer();

    self.name = self.mode === 'auto'
      ? 'hybrid(auto)'
      : self.mode === 'fixed'
        ? `hybrid(gpu 0-${self.fixed - 1} | wasm ${self.fixed}-${n - 1})`
        : 'hybrid(schedule)';
    self.tel.gauge('hybrid.split', self.split);
    self.tel.gauge('host.emb_bytes', self.embTable.byteLength);
    return self;
  }

  /** Detach `embTable` from any raw `.sil` ArrayBuffer (compressing >512 MiB tables to FP16 automatically). */
  detachHostBuffer(): TokenEmbedTable {
    if (this.gpu) {
      this.embTable = this.gpu.detachHostBuffer();
    } else {
      this.embTable.detach();
    }
    this.tel.gauge('host.emb_bytes', this.embTable.byteLength);
    return this.embTable;
  }

  resetKv(): void {
    this.gpu?.resetKv();
    this.wasm?.resetKv();
  }
  destroy(): void {
    this.gpu?.destroy();
    this.wasm?.destroy();
  }
  ffnSparsity(): number {
    return this.wasm ? this.wasm.ffnSparsity() : 0;
  }
  schedulerStats(): { mode: string; split: number; switches: number; histogram: Record<number, number>; model: string; residency?: HybridResidency } {
    return {
      mode: this.mode,
      split: this.split,
      switches: this.switches,
      histogram: Object.fromEntries(this.splitHistogram),
      model: this.balancer.describe(),
      residency: this.residency,
    };
  }

  embed(token: number): Float32Array {
    return this.embTable.row(token);
  }
  requireGpu(): WebGpuEngine {
    if (!this.gpu) throw new Error('hybrid: WebGPU segment evicted under single-residency wasm-only mode');
    return this.gpu;
  }
  requireWasm(): WasmEngine {
    if (!this.wasm) throw new Error('hybrid: WASM segment evicted under single-residency gpu-only mode');
    return this.wasm;
  }

  private async migrate(from: number, to: number, pos: number): Promise<void> {
    await migrateHybridKvSlice(this, from, to, 0, pos, true);
  }

  chooseDecodeSplit(pos: number): number {
    if (this.mode === 'fixed') return this.fixed;
    if (this.mode === 'schedule') return this.schedule[pos % this.schedule.length];
    const d = this.balancer.pickDecode(this.split);
    if (d.split !== this.split) {
      this.tel.info(`${d.reason}: split ${this.split}→${d.split}/${this.cfg.nLayers} (${this.balancer.describe()})`);
    }
    return d.split;
  }

  async stepInterior(token: number, pos: number, s: number, needHead: boolean): Promise<ForwardResult | null> {
    const N = this.cfg.nLayers;
    const c = this.cfg;
    const tel = this.tel;
    let x = this.embed(token);
    let v0: Float32Array | null = null;

    if (s > 0) {
      const gpu = this.requireGpu();
      const head = s === N && needHead;
      const t0 = performance.now();
      const r = await gpu.runSegment({ x, pos, l0: 0, l1: s, head, read: s < N || head, wait: false });
      const ms = performance.now() - t0;
      tel.record('hybrid.gpu', ms);
      if (head) {
        const logits = r.logits!;
        return { token: softcapAndArgmax(logits, c), logits };
      }
      if (s === N) return null;
      x = r.x!;
      v0 = r.v0 ?? null;
    }

    const wasm = this.requireWasm();
    wasm.setHidden(x, v0);
    let layersMs = 0;
    const inBrowserMain = typeof document !== 'undefined';
    if (inBrowserMain && c.dModel >= 768 && N - s > 2) {
      let frameStart = performance.now();
      for (let l = s; l < N; l += 2) {
        const end = Math.min(N, l + 2);
        const ts = performance.now();
        wasm.runLayers(pos, l, end);
        layersMs += performance.now() - ts;
        if (end < N && performance.now() - frameStart >= 18) {
          await new Promise((res) => setTimeout(res, 0));
          frameStart = performance.now();
        }
      }
    } else {
      const t1 = performance.now();
      wasm.runLayers(pos, s, N);
      layersMs = performance.now() - t1;
    }
    tel.record('hybrid.cpu_layers', layersMs);

    if (!needHead) return null;
    const t2 = performance.now();
    const res = wasm.head();
    const headMs = performance.now() - t2;
    tel.record('hybrid.cpu_head', headMs);
    return res;
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    const N = this.cfg.nLayers;
    const s = this.chooseDecodeSplit(pos);
    if (s !== this.split) {
      await this.migrate(this.split, s, pos);
      this.split = s;
      this.switches++;
    }
    this.splitHistogram.set(s, (this.splitHistogram.get(s) ?? 0) + 1);
    this.tel.gauge('hybrid.split', s);

    if (s === N) {
      const gpu = this.requireGpu();
      const t0 = performance.now();
      const res = await gpu.forward(token, pos);
      const ms = performance.now() - t0;
      this.tel.record('hybrid.gpu', ms);
      if (this.mode === 'auto') this.balancer.observeDecodeStep(N, ms);
      return res;
    }

    const inBrowserMain = typeof document !== 'undefined';
    if (s === 0 && !(inBrowserMain && this.cfg.dModel >= 768 && N > 2)) {
      const wasm = this.requireWasm();
      const t0 = performance.now();
      const res = await wasm.forward(token, pos);
      const ms = performance.now() - t0;
      this.tel.record('hybrid.cpu_layers', ms);
      if (this.mode === 'auto') this.balancer.observeDecodeStep(0, ms);
      return res;
    }

    const t0 = performance.now();
    const res = await this.stepInterior(token, pos, s, true);
    const ms = performance.now() - t0;
    if (this.mode === 'auto') this.balancer.observeDecodeStep(s, ms);
    if (!res) throw new Error('hybrid: forward produced no logits');
    return res;
  }

  async forwardGreedy(token: number, pos: number, recent?: Uint32Array, repPenalty = 1.0): Promise<number> {
    const N = this.cfg.nLayers;
    const s = this.chooseDecodeSplit(pos);
    if (s !== this.split) {
      await this.migrate(this.split, s, pos);
      this.split = s;
      this.switches++;
    }
    this.splitHistogram.set(s, (this.splitHistogram.get(s) ?? 0) + 1);
    this.tel.gauge('hybrid.split', s);

    if (s === N) {
      const gpu = this.requireGpu();
      const t0 = performance.now();
      const next = await gpu.forwardGreedy(token, pos, recent, repPenalty);
      const ms = performance.now() - t0;
      this.tel.record('hybrid.gpu', ms);
      if (this.mode === 'auto') this.balancer.observeDecodeStep(N, ms);
      return next;
    }

    const inBrowserMain = typeof document !== 'undefined';
    if (s === 0 && !(inBrowserMain && this.cfg.dModel >= 768 && N > 2)) {
      const wasm = this.requireWasm();
      const t0 = performance.now();
      const next = await wasm.forwardGreedy(token, pos, recent, repPenalty);
      const ms = performance.now() - t0;
      this.tel.record('hybrid.cpu_layers', ms);
      if (this.mode === 'auto') this.balancer.observeDecodeStep(0, ms);
      return next;
    }

    const t0 = performance.now();
    await this.stepInterior(token, pos, s, false);
    const t2 = performance.now();
    const next = this.requireWasm().headGreedy(recent, repPenalty);
    this.tel.record('hybrid.cpu_head', performance.now() - t2);
    const ms = performance.now() - t0;
    if (this.mode === 'auto') this.balancer.observeDecodeStep(s, ms);
    return next;
  }

  async forwardBurst(token: number, startPos: number, steps: number): Promise<Int32Array> {
    if (steps <= 0) return new Int32Array(0);
    const N = this.cfg.nLayers;
    if (this.mode !== 'schedule') {
      const s = this.chooseDecodeSplit(startPos);
      if (s === N && this.split === N && this.gpu) {
        const t0 = performance.now();
        const out = await this.gpu.forwardBurst(token, startPos, steps);
        const ms = performance.now() - t0;
        this.tel.record('hybrid.gpu', ms);
        this.splitHistogram.set(N, (this.splitHistogram.get(N) ?? 0) + steps);
        return out;
      }
      if (s === 0 && this.split === 0 && this.wasm) {
        const t0 = performance.now();
        const out = await this.wasm.forwardBurst(token, startPos, steps);
        const ms = performance.now() - t0;
        this.tel.record('hybrid.cpu_layers', ms);
        this.splitHistogram.set(0, (this.splitHistogram.get(0) ?? 0) + steps);
        return out;
      }
    }
    const out = new Int32Array(steps);
    let cur = token;
    for (let i = 0; i < steps; i++) {
      cur = await this.forwardGreedy(cur, startPos + i);
      out[i] = cur;
    }
    return out;
  }

  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    await runHybridPrefill(this, this.mode, this.fixed, tokens, start);
  }

  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    const N = this.cfg.nLayers;
    const s = this.split;
    if (s === 0) {
      const w = await this.requireWasm().profileToken(token, pos);
      return { ...w, split: 0 };
    }
    if (s === N) {
      const g = await this.requireGpu().profileToken(token, pos);
      return { ...g, split: N };
    }
    const gpu = this.requireGpu();
    const wasm = this.requireWasm();
    const g = await gpu.profileSegment({ x: this.embed(token), pos, l0: 0, l1: s, head: false });
    const h = await gpu.readHidden();
    wasm.setHidden(h.x, h.v0);
    const w = await wasm.profileSegment(token, pos, s, N, false, true);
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
