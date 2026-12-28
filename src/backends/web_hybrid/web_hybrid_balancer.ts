// Load balancer and residency types for the hybrid WebGPU + WASM engine.
import { activeBytesFromConfig, silLayout, type SilConfig } from '../../core/web_silicon_format.js';

export type PrefillMode = 'gpu' | 'cpu' | 'pipe';
export type HybridResidency = 'gpu-only' | 'wasm-only' | 'partitioned' | 'sliced-pipe' | 'dual';

export function modelStreamedBytesFromCfg(cfg: SilConfig): { total: number; perLayer: number; head: number } {
  const lay = silLayout(cfg);
  const total = activeBytesFromConfig(cfg);
  return { total, perLayer: Math.max(1, lay.layerBytes), head: lay.headBytes };
}

export function trimmedMean(vals: number[]): number {
  if (!vals.length) return NaN;
  if (vals.length <= 2) return Math.min(...vals);
  const s = [...vals].sort((a, b) => a - b);
  const keep = s.slice(0, s.length - 1);
  return keep.reduce((a, b) => a + b, 0) / keep.length;
}

export class LoadBalancer {
  gpuFullMs = NaN;
  cpuFullMs = NaN;
  gpuA = 0;
  gpuB = NaN;
  bC = NaN;
  hC = NaN;
  gpuPrefillTokMs = NaN;
  cpuPrefillTokMs = NaN;
  pipeSplit = 0;
  pipePrefillTokMs = NaN;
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

    const estGpuLayer = Math.max(0.001, Math.min(cal.gpuFullMs, cal.gpuPrefillTokMs) / Math.max(1, N));
    const aEst = Math.max(0, cal.gpuMidMs - estGpuLayer * cal.midLayers);
    this.gpuA = aEst;
    this.gpuB = cal.midLayers > 0 ? Math.max(0.001, (cal.gpuMidMs - aEst) / cal.midLayers) : estGpuLayer;

    this.baselineSplitMs.set(0, cal.cpuFullMs);
    this.baselineSplitMs.set(N, cal.gpuFullMs);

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
    return to < from ? 0.14 + layers * this.migGpuToCpuPerLayerMs : layers * this.migCpuToGpuPerLayerMs;
  }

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

  observeDecodeStep(split: number, ms: number): void {
    if (this.probeSplit === split && this.probeReturnSplit !== null) {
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
      this.baselineSplitMs.set(split, base * 0.9 + ms * 0.1);
    }

    if (base !== undefined && this.activeEmaMs > base * 1.45 && ms > base * 1.35) {
      this.driftStreak++;
    } else {
      this.driftStreak = 0;
    }
  }

  pickDecode(cur: number): { split: number; reason: string } {
    if (this.probeSplit !== null) return { split: this.probeSplit, reason: 'probe' };

    if (this.driftStreak >= 8) {
      this.driftStreak = 0;
      if (this.minSplit < this.maxSplit) {
        const alt = cur === this.maxSplit ? this.minSplit : this.maxSplit;
        const altPred = this.predict(alt, true);
        if (Number.isFinite(altPred) && altPred < this.activeEmaMs * 1.15) {
          this.probeReturnSplit = cur;
          this.probeSplit = alt;
          return { split: alt, reason: 'drift-probe' };
        }
      }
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
