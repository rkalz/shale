// Hybrid engine (Wave 1): zero-regret phase-aware WebGPU + WASM runtime with load-time sub-layer
// micro-calibration, concurrent 2-stage GPU+CPU pipelined prefill, single-submit batched KV migration,
// direct zero-overhead endpoint fast-paths (s = 0 and s = N), and passive thermal-drift monitoring.
//
// Layers [0, s) run on the GPU, layers [s, N) (+ lm_head) on the CPU, so a token crosses the device
// boundary at most once (hidden state, plus V0 for value-residual models). Both devices hold weights
// and a KV cache for every layer; when `s` changes, the KV rows of the layers that change owner are
// migrated in a single batched transfer, so any split can be used at any time. s = N runs everything
// (incl. lm_head) directly on WebGPU and s = 0 runs everything directly in WASM, guaranteeing at worst
// the faster of exclusive WebGPU or WASM while beating both whenever concurrent pipelining or phase
// specialization wins.
import { parseSil, softcapAndArgmax, type SilConfig, type SilMatrix, type SilModel } from '../../core/web_silicon_format.js';
import { WasmEngine } from '../wasm/wasm_host.js';
import { WebGpuEngine } from '../webgpu/webgpu_engine.js';
import { Telemetry, silent } from '../../runtime/web_telemetry.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type HybridSplit, type ProfileResult } from '../web_backend.js';

export type PrefillMode = 'gpu' | 'cpu' | 'pipe';
export type HybridResidency = 'gpu-only' | 'wasm-only' | 'partitioned' | 'sliced-pipe' | 'dual';

function matBytes(m: SilMatrix): number {
  return (m.f32?.byteLength ?? 0) + (m.qs?.byteLength ?? 0) + (m.sc?.byteLength ?? 0);
}

function modelStreamedBytes(m: SilModel): { total: number; perLayer: number; head: number } {
  const head = m.rmsFinal.byteLength + matBytes(m.head);
  let layersBytes = 0;
  for (const L of m.layers) {
    layersBytes += L.rmsAtt.byteLength + L.rmsFfn.byteLength + (L.rmsSubAtt?.byteLength ?? 0) + (L.rmsSubFfn?.byteLength ?? 0);
    layersBytes += matBytes(L.wq) + matBytes(L.wk) + matBytes(L.wv) + matBytes(L.wo) + matBytes(L.w1) + matBytes(L.w3) + matBytes(L.w2);
  }
  const perLayer = m.layers.length > 0 ? layersBytes / m.layers.length : 1;
  return { total: m.cfg.dModel * 4 + head + layersBytes, perLayer, head };
}

function trimmedMean(vals: number[]): number {
  if (!vals.length) return NaN;
  if (vals.length <= 2) return Math.min(...vals);
  const s = [...vals].sort((a, b) => a - b);
  // Drop the single highest sample to filter out one-off GC / OS scheduling spikes
  const keep = s.slice(0, s.length - 1);
  return keep.reduce((a, b) => a + b, 0) / keep.length;
}

/**
 * Online + load-calibrated cost model and phase-aware split selector.
 * Eliminates blind runtime probes that previously stalled GPU-bound models on CPU layers, while
 * passively monitoring active step latency so genuine thermal throttling triggers a 1-token re-probe.
 */
export class LoadBalancer {
  gpuFullMs = NaN;          // s = N decode (incl. GPU lm_head + logits readback)
  cpuFullMs = NaN;          // s = 0 decode (direct WASM shale_forward)
  gpuA = 0;                 // GPU segment fixed handoff/readback overhead (ms)
  gpuB = NaN;               // GPU marginal ms per layer (decode)
  bC = NaN;                 // CPU ms per layer
  hC = NaN;                 // CPU lm_head ms
  gpuPrefillTokMs = NaN;    // Pure GPU batched prefill ms/token
  cpuPrefillTokMs = NaN;    // Pure CPU native prefill ms/token
  pipeSplit = 0;            // Throughput-balanced GPU layer count for 2-stage pipelined prefill
  pipePrefillTokMs = NaN;   // Empirically measured pipelined prefill ms/token (incl. KV sync)
  migGpuToCpuPerLayerMs = 0.025;
  migCpuToGpuPerLayerMs = 0.004;

  decodeSplit = 0;
  minSplit = 0;
  maxSplit: number;
  residencyTag = 'dual';
  private baselineSplitMs = new Map<number, number>();
  private activeEmaMs = NaN;
  private driftStreak = 0;
  private probeReturnSplit: number | null = null;
  private probeSplit: number | null = null;

  constructor(private nLayers: number) {
    this.maxSplit = nLayers;
  }

  setBounds(minSplit: number, maxSplit: number, residencyTag = this.residencyTag): void {
    this.minSplit = Math.max(0, Math.min(this.nLayers, minSplit));
    this.maxSplit = Math.max(this.minSplit, Math.min(this.nLayers, maxSplit));
    this.decodeSplit = Math.max(this.minSplit, Math.min(this.maxSplit, this.decodeSplit));
    this.residencyTag = residencyTag;
  }

  setCalibration(cal: {
    gpuFullMs: number;
    cpuFullMs: number;
    gpuMidMs: number;
    midLayers: number;
    bC: number;
    hC: number;
    gpuPrefillTokMs: number;
    cpuPrefillTokMs: number;
    pipeSplit?: number;
    pipePrefillTokMs?: number;
    migGpuToCpuPerLayerMs?: number;
  }): void {
    const N = this.nLayers;
    this.gpuFullMs = cal.gpuFullMs;
    this.cpuFullMs = cal.cpuFullMs;
    this.bC = cal.bC;
    this.hC = cal.hC;
    this.gpuPrefillTokMs = cal.gpuPrefillTokMs;
    this.cpuPrefillTokMs = cal.cpuPrefillTokMs;
    if (cal.pipeSplit !== undefined && cal.pipePrefillTokMs !== undefined) {
      this.pipeSplit = cal.pipeSplit;
      this.pipePrefillTokMs = cal.pipePrefillTokMs;
    }
    if (cal.migGpuToCpuPerLayerMs !== undefined && Number.isFinite(cal.migGpuToCpuPerLayerMs)) {
      this.migGpuToCpuPerLayerMs = cal.migGpuToCpuPerLayerMs;
    }

    // Fit linear GPU segment cost T_gpu_seg(s) = gpuA + gpuB * s from mid-segment readback + full pass
    const estGpuLayer = Math.max(0.001, Math.min(cal.gpuFullMs, cal.gpuPrefillTokMs) / Math.max(1, N));
    const aEst = Math.max(0, cal.gpuMidMs - estGpuLayer * cal.midLayers);
    this.gpuA = aEst;
    this.gpuB = cal.midLayers > 0 ? Math.max(0.001, (cal.gpuMidMs - aEst) / cal.midLayers) : estGpuLayer;

    this.baselineSplitMs.set(0, cal.cpuFullMs);
    this.baselineSplitMs.set(N, cal.gpuFullMs);

    // Pick lowest-latency decode split; interior splits must beat both endpoints by >= 4% to justify boundary copy
    let bestSplit = cal.gpuFullMs <= cal.cpuFullMs ? N : 0;
    let bestMs = Math.min(cal.gpuFullMs, cal.cpuFullMs);
    for (let s = 1; s < N; s++) {
      const p = this.predict(s, true);
      if (Number.isFinite(p) && p < bestMs * 0.96) {
        bestMs = p;
        bestSplit = s;
      }
    }
    this.decodeSplit = bestSplit;
    this.baselineSplitMs.set(bestSplit, bestMs);
    this.activeEmaMs = bestMs;
  }

  /** Predicted ms per decode token for split `s`. */
  predict(s: number, head: boolean): number {
    const N = this.nLayers;
    if (s === 0) return head ? this.cpuFullMs : N * this.bC;
    if (s === N) return head ? this.gpuFullMs : this.gpuPrefillTokMs;
    if (Number.isNaN(this.gpuB) || Number.isNaN(this.bC)) return NaN;
    return this.gpuA + this.gpuB * s + (N - s) * this.bC + (head ? (Number.isNaN(this.hC) ? 0 : this.hC) : 0);
  }

  private estMigrateMs(from: number, to: number): number {
    if (from === to) return 0;
    const layers = Math.abs(to - from);
    // GPU -> CPU requires 1 batched mapAsync (~0.14 ms fence + per-layer DMA); CPU -> GPU is async writeBuffer
    return to < from ? 0.14 + layers * this.migGpuToCpuPerLayerMs : layers * this.migCpuToGpuPerLayerMs;
  }

  /** Choose the fastest prefill execution strategy ('gpu' | 'cpu' | 'pipe') for `nTokens`. */
  pickPrefill(nTokens: number, curSplit: number, targetSplit: number): { mode: PrefillMode; pipeSplit: number } {
    const N = this.nLayers;
    if (this.minSplit === N) return { mode: 'gpu', pipeSplit: N };
    if (this.maxSplit === 0) return { mode: 'cpu', pipeSplit: 0 };
    if (N < 2 || Number.isNaN(this.gpuPrefillTokMs) || Number.isNaN(this.cpuPrefillTokMs)) {
      if (this.maxSplit === N && this.minSplit > 0) return { mode: 'gpu', pipeSplit: this.pipeSplit };
      if (this.minSplit === 0 && this.maxSplit < N) return { mode: 'cpu', pipeSplit: this.pipeSplit };
      return { mode: targetSplit >= Math.ceil(N / 2) ? 'gpu' : 'cpu', pipeSplit: this.pipeSplit };
    }
    let bestMode: PrefillMode = 'gpu';
    let bestMs = Infinity;

    if (this.maxSplit === N) {
      const gpuTotal = this.estMigrateMs(curSplit, N) + nTokens * this.gpuPrefillTokMs + this.estMigrateMs(N, targetSplit);
      bestMode = 'gpu';
      bestMs = gpuTotal;
    }
    if (this.minSplit === 0) {
      const cpuTotal = this.estMigrateMs(curSplit, 0) + nTokens * this.cpuPrefillTokMs + this.estMigrateMs(0, targetSplit);
      if (cpuTotal < bestMs) {
        bestMode = 'cpu';
        bestMs = cpuTotal;
      }
    }

    const canPipe = this.pipeSplit > 0 && this.pipeSplit < N
      && this.pipeSplit >= this.minSplit && this.pipeSplit <= this.maxSplit
      && this.minSplit < N && this.maxSplit > 0;
    if (nTokens >= 6 && canPipe && Number.isFinite(this.pipePrefillTokMs)) {
      const pipeTotal = this.estMigrateMs(curSplit, this.pipeSplit)
        + nTokens * this.pipePrefillTokMs
        + this.estMigrateMs(this.pipeSplit, targetSplit);
      if (pipeTotal < bestMs * 0.97) {
        bestMode = 'pipe';
        bestMs = pipeTotal;
      }
    }
    if (!Number.isFinite(bestMs) && canPipe) {
      return { mode: 'pipe', pipeSplit: this.pipeSplit };
    }
    return { mode: bestMode, pipeSplit: this.pipeSplit };
  }

  /** Observe an actual decode step duration on `split` and update passive drift detector. */
  observeDecodeStep(split: number, ms: number): void {
    if (this.probeSplit === split && this.probeReturnSplit !== null) {
      // Single-token probe completed: commit only if it genuinely beat the degraded active EMA by >= 5%
      this.baselineSplitMs.set(split, ms);
      if (split === 0) this.cpuFullMs = ms;
      else if (split === this.nLayers) this.gpuFullMs = ms;

      if (ms < this.activeEmaMs * 0.95) {
        this.decodeSplit = split;
        this.activeEmaMs = ms;
      } else {
        this.decodeSplit = this.probeReturnSplit;
      }
      this.probeSplit = null;
      this.probeReturnSplit = null;
      this.driftStreak = 0;
      return;
    }

    this.activeEmaMs = Number.isNaN(this.activeEmaMs) ? ms : this.activeEmaMs * 0.82 + ms * 0.18;
    const base = this.baselineSplitMs.get(split);
    if (base !== undefined && ms < base) {
      // Track best observed steady-state speed smoothly
      this.baselineSplitMs.set(split, base * 0.9 + ms * 0.1);
    }

    // Passive drift detection: only consider re-probing if latency sustained > 1.45x over baseline for 8+ steps
    if (base !== undefined && this.activeEmaMs > base * 1.45 && ms > base * 1.35) {
      this.driftStreak++;
    } else {
      this.driftStreak = 0;
    }
  }

  /** Pick the split for the next decode step (zero spurious probes in steady state). */
  pickDecode(cur: number): { split: number; reason: string } {
    if (this.probeSplit !== null) return { split: this.probeSplit, reason: 'probe' };

    if (this.driftStreak >= 8) {
      this.driftStreak = 0;
      if (this.minSplit < this.maxSplit) {
        const alt = cur === this.maxSplit ? this.minSplit : this.maxSplit;
        const altPred = this.predict(alt, true);
        // Never probe an alternative device predicted to be much slower than even the drifted latency
        if (Number.isFinite(altPred) && altPred < this.activeEmaMs * 1.15) {
          this.probeReturnSplit = cur;
          this.probeSplit = alt;
          return { split: alt, reason: 'drift-probe' };
        }
      }
      // Re-anchor baseline to current thermal regime so we don't spin
      this.baselineSplitMs.set(cur, this.activeEmaMs);
    }

    return { split: this.decodeSplit, reason: this.decodeSplit === cur ? 'hold' : 'rebalance' };
  }

  describe(): string {
    const g = Number.isFinite(this.gpuFullMs) ? `${this.gpuFullMs.toFixed(2)}ms` : '?';
    const c = Number.isFinite(this.cpuFullMs) ? `${this.cpuFullMs.toFixed(2)}ms` : '?';
    const gp = Number.isFinite(this.gpuPrefillTokMs) ? `${this.gpuPrefillTokMs.toFixed(2)}` : '?';
    const cp = Number.isFinite(this.cpuPrefillTokMs) ? `${this.cpuPrefillTokMs.toFixed(2)}` : '?';
    const pp = Number.isFinite(this.pipePrefillTokMs) ? `, pipe@${this.pipeSplit} ${this.pipePrefillTokMs.toFixed(2)}ms/tok` : '';
    return `dec(gpu=${g}, cpu=${c}) pre(gpu=${gp}, cpu=${cp}ms/tok${pp}) res=${this.residencyTag}`;
  }
}

export class HybridEngine implements Engine {
  name = '';
  cfg!: SilConfig;
  /** Current number of layers resident/active on the GPU. */
  split = 0;
  gpu: WebGpuEngine | null = null;
  wasm: WasmEngine | null = null;
  tokEmb!: Float32Array;
  residency: HybridResidency = 'dual';
  tel: Telemetry = silent;
  warmedUp = false;
  readonly splitHistogram = new Map<number, number>();
  switches = 0;
  private mode: 'auto' | 'fixed' | 'schedule' = 'auto';
  private fixed = 0;
  private schedule: number[] = [];
  private balancer!: LoadBalancer;

  static async create(
    wasmModule: BufferSource | WebAssembly.Module,
    device: GPUDevice,
    sil: ArrayBuffer,
    opts: { split?: HybridSplit; telemetry?: Telemetry; kernels?: string; detachHostBuffer?: boolean; wasmMt?: BufferSource | null; threads?: number | 'auto' } = {},
  ): Promise<HybridEngine> {
    const model = parseSil(sil);
    const n = model.cfg.nLayers;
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
    self.cfg = model.cfg;
    self.tokEmb = model.tokEmb;
    self.balancer = new LoadBalancer(n);
    const streamed = modelStreamedBytes(model);

    if (self.mode === 'auto') {
      self.gpu = await WebGpuEngine.create(device, model, { nLayers: n, head: true, kernels: opts.kernels, tokEmb: self.tokEmb });
      await self.calibrateAtLoad(wasmModule, sil, streamed);
      self.split = self.balancer.decodeSplit;
    } else if (self.mode === 'fixed') {
      const s = self.fixed;
      if (s === n) {
        self.gpu = await WebGpuEngine.create(device, model, { nLayers: n, head: true, kernels: opts.kernels, tokEmb: self.tokEmb });
        await self.gpu.warm();
        self.wasm = null;
        self.residency = 'gpu-only';
        self.balancer.setBounds(n, n, 'gpu-only');
      } else if (s === 0) {
        self.gpu = null;
        self.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: 0, lastLayer: n, includeEmb: true, includeHead: true, wasmMt: opts.wasmMt, threads: opts.threads });
        self.residency = 'wasm-only';
        self.balancer.setBounds(0, 0, 'wasm-only');
      } else {
        // Disjoint 1.0x single-copy partition: GPU owns [0, s) only; WASM owns [s, n) + head (no tok_emb, no lower layers)
        self.gpu = await WebGpuEngine.create(device, model, { nLayers: s, head: false, kernels: opts.kernels, tokEmb: self.tokEmb });
        self.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: s, lastLayer: n, includeEmb: false, includeHead: true, wasmMt: opts.wasmMt, threads: opts.threads });
        await self.gpu.warm();
        self.residency = 'partitioned';
        self.balancer.setBounds(s, s, `part[0..${s}|${s}..${n})`);
      }
      self.warmedUp = true;
      self.split = s;
    } else {
      // Schedule mode: allocate only the [minS, maxS] envelope required by the schedule
      const minS = Math.min(...self.schedule);
      const maxS = Math.max(...self.schedule);
      if (maxS > 0) {
        self.gpu = await WebGpuEngine.create(device, model, {
          nLayers: maxS,
          head: self.schedule.includes(n),
          kernels: opts.kernels,
          tokEmb: self.tokEmb,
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
    self.tel.gauge('host.emb_bytes', self.tokEmb.byteLength);
    return self;
  }

  /** Copy `tokEmb` into a standalone Float32Array (shared with WebGpuEngine) so raw `.sil` layer bytes can be GC'd. */
  detachHostBuffer(): Float32Array {
    if (this.gpu) {
      this.tokEmb = this.gpu.detachHostBuffer();
    } else if (this.tokEmb.byteOffset !== 0 || this.tokEmb.buffer.byteLength !== this.tokEmb.byteLength) {
      this.tokEmb = this.tokEmb.slice();
    }
    this.tel.gauge('host.emb_bytes', this.tokEmb.byteLength);
    return this.tokEmb;
  }

  /**
   * Sub-layer load-time micro-calibration + Wave 2 single/sliced weight residency optimization:
   * - On > 20 MiB models, benchmarks CPU per-layer cost on a tiny 1-layer WASM probe (~8-26 MiB)
   *   instead of allocating the full .sil image in WASM linear memory (saving up to 826 MiB peak RAM).
   * - Once decode & prefill splits are calibrated, evicts redundant WASM or WebGPU memory whenever
   *   one device wins by >= 2.5x (or > 20 MiB single-device convergence), or replaces WASM with a
   *   compact [s_min, N) tail slice when concurrent `pipe@s` prefill is active.
   */
  private async calibrateAtLoad(
    wasmModule: BufferSource | WebAssembly.Module,
    sil: ArrayBuffer,
    streamed: { total: number; perLayer: number; head: number },
  ): Promise<void> {
    const c = this.cfg;
    const N = c.nLayers;
    const mid = Math.max(1, Math.floor(N / 2));
    const activeMB = streamed.total / 1048576;
    const gpu = this.gpu!;

    // 1. Untimed GPU pipeline compilation warmup
    await gpu.forwardGreedy(0, 0);
    this.warmedUp = true;

    // 2. GPU full decode (s = N, head = true, 4-byte GPU ARGMAX)
    const gpuReps = activeMB <= 6 ? 5 : activeMB <= 20 ? 3 : 2;
    const gpuSamples: number[] = [];
    for (let r = 0; r < gpuReps; r++) {
      const t0 = performance.now();
      await gpu.forwardGreedy(r % Math.max(1, c.vocab), Math.min(r, c.maxSeq - 1));
      gpuSamples.push(performance.now() - t0);
    }
    const gpuFullMs = trimmedMean(gpuSamples);

    // 3. GPU mid-segment readback (s = mid, head = false, read = true)
    const emb0 = this.embed(1 % Math.max(1, c.vocab));
    let gpuMidMs = gpuFullMs * (mid / Math.max(1, N));
    if (N >= 2) {
      const t0 = performance.now();
      await gpu.runSegment({ x: emb0, pos: 0, l0: 0, l1: mid, head: false, read: true });
      gpuMidMs = performance.now() - t0;
    }

    // 4. Batched GPU prefill per-token cost
    const preBatch = Math.max(1, Math.min(c.maxSeq - 1, activeMB <= 20 ? 8 : activeMB <= 200 ? 4 : 2));
    const calToks = new Int32Array(Math.max(12, preBatch));
    for (let i = 0; i < calToks.length; i++) calToks[i] = (i + 1) % Math.max(1, c.vocab);
    const tGp0 = performance.now();
    await gpu.prefill(calToks.subarray(0, preBatch), 0);
    const gpuPrefillTokMs = (performance.now() - tGp0) / preBatch;

    // 5. Peak-safe CPU decode & prefill calibration:
    //    <= 20 MiB models instantiate full WASM (~4-16 MiB); > 20 MiB models probe a single layer (~8-26 MiB).
    let cpuFullMs: number;
    let bC: number;
    let hC: number;
    let cpuPrefillTokMs: number;

    if (activeMB <= 20) {
      this.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: 0, lastLayer: N, includeEmb: true, includeHead: true });
      // Trigger V8 TurboFan / SpiderMonkey Ion WASM tier-up before timing
      await this.wasm.forwardGreedy(0, 0);
      if (activeMB <= 4) await this.wasm.forwardGreedy(1 % Math.max(1, c.vocab), 1 % Math.max(1, c.maxSeq));

      const cpuReps = activeMB <= 6 ? 5 : 3;
      const cpuSamples: number[] = [];
      for (let r = 0; r < cpuReps; r++) {
        const t0 = performance.now();
        await this.wasm.forwardGreedy(r % Math.max(1, c.vocab), Math.min(r, c.maxSeq - 1));
        cpuSamples.push(performance.now() - t0);
      }
      cpuFullMs = trimmedMean(cpuSamples);

      const nTail = Math.max(1, N - mid);
      const tL0 = performance.now();
      this.wasm.runLayers(0, mid, N);
      bC = (performance.now() - tL0) / nTail;

      const tH0 = performance.now();
      this.wasm.headGreedy();
      hC = performance.now() - tH0;

      const tCp0 = performance.now();
      await this.wasm.prefill(calToks.subarray(0, preBatch), 0);
      cpuPrefillTokMs = (performance.now() - tCp0) / preBatch;
    } else {
      const includeProbeHead = activeMB <= 120;
      let probe: WasmEngine | null = await WasmEngine.create(wasmModule, sil, {
        firstLayer: 0,
        lastLayer: Math.min(1, N),
        includeEmb: false,
        includeHead: includeProbeHead,
      });
      probe.setHidden(emb0, null);
      if (activeMB <= 100) probe.runLayers(0, 0, Math.min(1, N)); // quick 1-layer JIT warm on medium models
      const tL0 = performance.now();
      probe.runLayers(0, 0, Math.min(1, N));
      bC = performance.now() - tL0;
      if (includeProbeHead && bC <= 2.0) {
        const tH0 = performance.now();
        probe.headGreedy();
        hC = performance.now() - tH0;
      } else {
        hC = bC * (streamed.head / Math.max(1, streamed.perLayer));
      }
      probe = null; // Release 1-layer probe WebAssembly.Memory immediately
      cpuFullMs = N * bC + hC;
      cpuPrefillTokMs = N * bC;
    }

    // 6. When CPU and GPU prefill rates are within 4.5x (and model <= 32 MiB), empirically benchmark
    // concurrent 2-stage GPU+CPU pipelined prefill on an 8..12 token micro-prompt.
    let pipeSplit: number | undefined;
    let pipePrefillTokMs: number | undefined;
    let migGpuToCpuPerLayerMs: number | undefined;
    const ratio = Math.max(gpuPrefillTokMs, cpuPrefillTokMs) / Math.max(1e-4, Math.min(gpuPrefillTokMs, cpuPrefillTokMs));
    const pipeTestN = Math.min(12, c.maxSeq - 1);
    if (N >= 4 && activeMB <= 32 && ratio <= 4.5 && pipeTestN >= 6) {
      const candSplit = Math.max(1, Math.min(N - 1, Math.round((N * cpuPrefillTokMs) / (gpuPrefillTokMs + cpuPrefillTokMs))));
      if (!this.wasm) {
        this.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: candSplit, lastLayer: N, includeEmb: false, includeHead: true });
      }
      // Warm pipeline staging buffers once, then measure pure pipelined ms/token + batched GPU->CPU KV sync
      this.split = candSplit;
      await this.runPipelinedPrefill(calToks.subarray(0, 4), 0, candSplit, candSplit, false);
      const tPipe0 = performance.now();
      await this.runPipelinedPrefill(calToks.subarray(0, pipeTestN), 0, candSplit, candSplit, false);
      const pipeElapsed = performance.now() - tPipe0;
      pipeSplit = candSplit;
      pipePrefillTokMs = pipeElapsed / pipeTestN;

      if (this.wasm.firstLayer === 0) {
        const tMig0 = performance.now();
        await this.migrateSlice(candSplit, 0, 0, pipeTestN, false);
        const migElapsed = performance.now() - tMig0;
        migGpuToCpuPerLayerMs = Math.max(0.005, (migElapsed - 0.12) / candSplit);
      }
    }

    this.balancer.setCalibration({
      gpuFullMs,
      cpuFullMs,
      gpuMidMs,
      midLayers: mid,
      bC,
      hC,
      gpuPrefillTokMs,
      cpuPrefillTokMs,
      pipeSplit,
      pipePrefillTokMs,
      migGpuToCpuPerLayerMs,
    });

    // 7. Determine exact active split envelope [sMin, sMax] across decode + all prompt lengths
    //    and evict or slice unused WASM / WebGPU weight backing.
    const decSplit = this.balancer.decodeSplit;
    let sMin = decSplit;
    let sMax = decSplit;
    for (const pLen of [1, 4, 8, 16, 32, Math.min(c.maxSeq, 128)]) {
      const pl = this.balancer.pickPrefill(pLen, decSplit, decSplit);
      if (pl.mode === 'cpu') sMin = 0;
      else if (pl.mode === 'gpu') sMax = N;
      else if (pl.mode === 'pipe') {
        sMin = Math.min(sMin, pl.pipeSplit);
        sMax = Math.max(sMax, pl.pipeSplit);
      }
    }

    const cpuToGpu = cpuFullMs / Math.max(1e-4, gpuFullMs);
    const gpuToCpu = gpuFullMs / Math.max(1e-4, cpuFullMs);

    if (sMin === N && (cpuToGpu >= 1.35 || activeMB > 20)) {
      // GPU dominates both decode and prefill: evict WASM linear memory completely (0 B WASM steady-state)
      this.wasm?.destroy();
      this.wasm = null;
      this.residency = 'gpu-only';
      this.balancer.setBounds(N, N, 'gpu-only');
    } else if (sMax === 0 && (gpuToCpu >= 1.35 || activeMB > 20)) {
      // CPU dominates both decode and prefill: ensure full WASM is loaded and destroy all GPU weight/KV buffers
      if (!this.wasm || this.wasm.firstLayer > 0 || !this.wasm.hasEmb) {
        this.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: 0, lastLayer: N, includeEmb: true, includeHead: true });
      }
      this.gpu?.destroy();
      this.gpu = null;
      this.residency = 'wasm-only';
      this.balancer.setBounds(0, 0, 'wasm-only');
    } else if ((sMin > 0 && sMin < N) || (sMax > 0 && sMax < N)) {
      // Phase-specialized / concurrent pipelined residency (e.g. Shale-13M pipe@5 + decode@10):
      // trim GPU upper layers above sMax and keep only WASM tail layers [sMin, N) (no tok_emb, no lower layers).
      if (sMax < N) this.gpu?.trimLayers(sMax, false);
      if (!this.wasm || this.wasm.firstLayer !== sMin || this.wasm.hasEmb !== (sMin === 0)) {
        this.wasm = await WasmEngine.create(wasmModule, sil, {
          firstLayer: sMin,
          lastLayer: N,
          includeEmb: sMin === 0,
          includeHead: true,
        });
      }
      this.residency = sMin > 0 && sMax === N ? 'sliced-pipe' : sMin > 0 && sMax < N ? 'partitioned' : 'dual';
      const tag = sMin > 0 && sMax === N
        ? `sliced[${sMin}..${N})`
        : sMin > 0 && sMax < N
          ? `part[0..${sMax}|${sMin}..${N})`
          : `dual[${sMin}..${sMax}]`;
      this.balancer.setBounds(sMin, sMax, tag);
    } else {
      // Low-margin small model (< 20 MiB, < 2.5x margin): keep full dual fallback armed for thermal drift
      if (!this.wasm || this.wasm.firstLayer > 0 || !this.wasm.hasEmb) {
        this.wasm = await WasmEngine.create(wasmModule, sil, { firstLayer: 0, lastLayer: N, includeEmb: true, includeHead: true });
      }
      this.residency = 'dual';
      this.balancer.setBounds(0, N, 'dual');
    }

    this.resetKv();
    this.switches = 0;
    this.splitHistogram.clear();
    this.tel.info(`hybrid calibrated -> split ${this.balancer.decodeSplit}/${N} (${this.balancer.describe()})`);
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

  private embed(token: number): Float32Array {
    const c = this.cfg;
    if (token < 0 || token >= c.vocab) token = 0;
    return this.tokEmb.subarray(token * c.dModel, (token + 1) * c.dModel);
  }

  private requireGpu(): WebGpuEngine {
    if (!this.gpu) throw new Error('hybrid: WebGPU segment evicted under single-residency wasm-only mode');
    return this.gpu;
  }
  private requireWasm(): WasmEngine {
    if (!this.wasm) throw new Error('hybrid: WASM segment evicted under single-residency gpu-only mode');
    return this.wasm;
  }

  /**
   * Batched KV migration of `[startPos, startPos + count)` across layers `[min(from,to), max(from,to))`.
   * CPU -> GPU uses zero-wait `queue.writeBuffer`; GPU -> CPU uses a single batched `readKvRange` DMA.
   */
  private async migrateSlice(from: number, to: number, startPos: number, count: number, recordTel = true): Promise<void> {
    if (count <= 0 || from === to) return;
    const gpu = this.requireGpu();
    const wasm = this.requireWasm();
    const t0 = performance.now();
    const lo = Math.min(from, to);
    const hi = Math.max(from, to);
    if (to > from) {
      for (let l = lo; l < hi; l++) {
        const k = wasm.readKvSlice('k', l, startPos, count);
        const v = wasm.readKvSlice('v', l, startPos, count);
        gpu.writeKvSlice(l, startPos, count, k, v);
      }
    } else {
      const all = await gpu.readKvRange(lo, hi, startPos, count);
      const segLen = count * this.cfg.kvDim;
      for (let i = 0; i < hi - lo; i++) {
        const base = i * 2 * segLen;
        wasm.writeKvSlice('k', lo + i, startPos, all.subarray(base, base + segLen), count);
        wasm.writeKvSlice('v', lo + i, startPos, all.subarray(base + segLen, base + 2 * segLen), count);
      }
    }
    const ms = performance.now() - t0;
    if (recordTel) {
      this.tel.record('hybrid.migrate', ms);
      this.tel.debug(`migrated KV layers ${lo}..${hi - 1} (${to > from ? 'cpu→gpu' : 'gpu→cpu'}, ${count} pos @${startPos}) in ${ms.toFixed(2)} ms`);
    }
  }

  private async migrate(from: number, to: number, pos: number): Promise<void> {
    await this.migrateSlice(from, to, 0, pos, true);
  }

  private chooseDecodeSplit(pos: number): number {
    if (this.mode === 'fixed') return this.fixed;
    if (this.mode === 'schedule') return this.schedule[pos % this.schedule.length];
    const d = this.balancer.pickDecode(this.split);
    if (d.split !== this.split) {
      this.tel.info(`${d.reason}: split ${this.split}→${d.split}/${this.cfg.nLayers} (${this.balancer.describe()})`);
    }
    return d.split;
  }

  /**
   * Concurrent 2-stage pipelined prefill: double-buffers WebGPU layers `[0, pipeSplit)` on micro-batch
   * `m + 1` in hardware while CPU WASM simultaneously executes layers `[pipeSplit, N)` on micro-batch `m`.
   */
  private async runPipelinedPrefill(
    tokens: ArrayLike<number>,
    start: number,
    pipeSplit: number,
    targetSplit: number,
    recordTel = true,
  ): Promise<void> {
    const P = tokens.length;
    const N = this.cfg.nLayers;
    if (P <= 0) return;

    if (start > 0 && this.split !== pipeSplit) {
      await this.migrateSlice(this.split, pipeSplit, 0, start, recordTel);
    }
    this.split = pipeSplit;

    const gpu = this.requireGpu();
    const wasm = this.requireWasm();
    const B = P <= 8 ? Math.max(2, Math.ceil(P / 3)) : P <= 20 ? 4 : Math.min(8, Math.max(4, Math.ceil(P / 6)));
    let curIdx = 0;
    let curCount = Math.min(B, P);
    let curSlot: 0 | 1 = 0;
    let inflight = gpu.submitPrefillChunk(curSlot, tokens, 0, curCount, start, pipeSplit);
    let gpuWaitMs = 0;
    let cpuWorkMs = 0;

    while (curIdx < P) {
      const w0 = performance.now();
      await inflight.promise;
      gpuWaitMs += performance.now() - w0;
      const packed = inflight.readAndUnmap();
      const prevPos = start + curIdx;
      const prevCount = curCount;

      const nextIdx = curIdx + curCount;
      if (nextIdx < P) {
        const nextCount = Math.min(B, P - nextIdx);
        const nextSlot = (curSlot ^ 1) as 0 | 1;
        // Dispatch next micro-batch to GPU hardware BEFORE starting synchronous CPU WASM execution
        inflight = gpu.submitPrefillChunk(nextSlot, tokens, nextIdx, nextCount, start + nextIdx, pipeSplit);
        curSlot = nextSlot;
        curCount = nextCount;
      }

      const c0 = performance.now();
      wasm.runLayersBatch(prevPos, prevCount, pipeSplit, N, packed);
      cpuWorkMs += performance.now() - c0;

      curIdx = nextIdx;
    }

    if (targetSplit !== pipeSplit) {
      // Sync newly computed KV slice [start, start + P) so targetSplit owns [0, start + P)
      await this.migrateSlice(pipeSplit, targetSplit, start, P, recordTel);
      this.split = targetSplit;
    }

    if (recordTel) {
      this.tel.record('hybrid.gpu', gpuWaitMs);
      this.tel.record('hybrid.cpu_layers', cpuWorkMs);
      this.tel.gauge('hybrid.split', this.split);
      this.splitHistogram.set(pipeSplit, (this.splitHistogram.get(pipeSplit) ?? 0) + P);
    }
  }

  private async stepInterior(token: number, pos: number, s: number, needHead: boolean): Promise<ForwardResult | null> {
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

    // Endpoint fast-paths: zero wrapper overhead, identical call depth to exclusive WebGPU / WASM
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
    const P = tokens.length;
    if (P === 0) return;
    const N = this.cfg.nLayers;
    if (start + P > this.cfg.maxSeq) throw new Error('prefill beyond max_seq_len');

    // Deterministic per-position schedule mode (used by bidirectional KV-migration parity tests)
    if (this.mode === 'schedule') {
      for (let i = 0; i < P; i++) {
        const pos = start + i;
        const s = this.chooseDecodeSplit(pos);
        if (s !== this.split) {
          await this.migrate(this.split, s, pos);
          this.split = s;
          this.switches++;
        }
        this.splitHistogram.set(s, (this.splitHistogram.get(s) ?? 0) + 1);
        this.tel.gauge('hybrid.split', s);
        await this.stepInterior(tokens[i], pos, s, false);
      }
      await this.gpu?.idle();
      return;
    }

    // Fixed split mode: direct endpoint delegation or concurrent 2-stage pipelined prefill
    if (this.mode === 'fixed') {
      const s = this.fixed;
      if (s !== this.split) {
        await this.migrate(this.split, s, start);
        this.split = s;
        this.switches++;
      }
      if (s === N) {
        const gpu = this.requireGpu();
        const t0 = performance.now();
        await gpu.prefill(tokens, start);
        this.tel.record('hybrid.gpu', performance.now() - t0);
        this.splitHistogram.set(N, (this.splitHistogram.get(N) ?? 0) + P);
        return;
      }
      if (s === 0) {
        const wasm = this.requireWasm();
        const t0 = performance.now();
        await wasm.prefill(tokens, start);
        this.tel.record('hybrid.cpu_layers', performance.now() - t0);
        this.splitHistogram.set(0, (this.splitHistogram.get(0) ?? 0) + P);
        return;
      }
      if (P >= 2) {
        await this.runPipelinedPrefill(tokens, start, s, s, true);
        return;
      }
      for (let i = 0; i < P; i++) await this.stepInterior(tokens[i], start + i, s, false);
      await this.gpu?.idle();
      return;
    }

    // Auto mode: phase-aware choice between batched GPU prefill, native WASM prefill, and 2-stage pipeline
    const targetSplit = this.balancer.decodeSplit;
    const plan = this.balancer.pickPrefill(P, this.split, targetSplit);

    if (plan.mode === 'pipe') {
      await this.runPipelinedPrefill(tokens, start, plan.pipeSplit, targetSplit, true);
      return;
    }

    if (plan.mode === 'gpu') {
      const gpu = this.requireGpu();
      if (start > 0 && this.split !== N) {
        await this.migrateSlice(this.split, N, 0, start, true);
        this.switches++;
      }
      this.split = N;
      const t0 = performance.now();
      await gpu.prefill(tokens, start);
      this.tel.record('hybrid.gpu', performance.now() - t0);
      this.splitHistogram.set(N, (this.splitHistogram.get(N) ?? 0) + P);
      if (targetSplit !== N) {
        await this.migrateSlice(N, targetSplit, start, P, true);
        this.split = targetSplit;
        this.switches++;
      }
      this.tel.gauge('hybrid.split', this.split);
      return;
    }

    // plan.mode === 'cpu'
    const wasm = this.requireWasm();
    if (start > 0 && this.split !== 0) {
      await this.migrateSlice(this.split, 0, 0, start, true);
      this.switches++;
    }
    this.split = 0;
    const inBrowserMain = typeof document !== 'undefined';
    const t0 = performance.now();
    if (inBrowserMain && this.cfg.dModel >= 768 && P > 2) {
      for (let i = 0; i < P; i++) {
        await this.stepInterior(tokens[i], start + i, 0, false);
        if ((i & 1) === 1) await new Promise((r) => setTimeout(r, 0));
      }
    } else {
      await wasm.prefill(tokens, start);
    }
    this.tel.record('hybrid.cpu_layers', performance.now() - t0);
    this.splitHistogram.set(0, (this.splitHistogram.get(0) ?? 0) + P);
    if (targetSplit !== 0) {
      await this.migrateSlice(0, targetSplit, start, P, true);
      this.split = targetSplit;
      this.switches++;
    }
    this.tel.gauge('hybrid.split', this.split);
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
