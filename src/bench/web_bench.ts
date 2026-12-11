// Platform-agnostic benchmark / profiling harness (no DOM, Node or GPU APIs; hosts inject engines + env).
// Benchmark / profiling harness: the web analogue of `shale --bench`, `--verify` and `--profile`.
// Environment-agnostic (Node + browser). Produces a structured, versioned JSON report that
// analyze.ts turns into Markdown tables and regression verdicts.
import type { Backend, Engine, EngineFactory, HybridSplit } from '../backends/web_backend.js';
import { Telemetry } from '../runtime/web_telemetry.js';
import { QUANT_NAMES, parseSil, type SilModel } from '../core/web_silicon_format.js';
import type { ProfileResult } from '../backends/web_backend.js';

export const REPORT_SCHEMA = 1;

export interface ModelInput { name: string; sil: ArrayBuffer; ref?: Ref }
export interface Ref { tokens: number[]; argmax: number[]; logits: number[][] }

export interface BenchOptions {
  models: ModelInput[];
  backends: Backend[];
  /** hybrid dispatch to test: 'auto' = the dynamic load balancer, 'sweep' = auto + every fixed split 1..N-1, or an explicit list (numbers and/or 'auto') */
  hybridSplits?: 'auto' | 'sweep' | (number | 'auto')[];
  promptTokens?: number;
  decodeTokens?: number;
  warmupTokens?: number;
  repeats?: number;
  profileTokens?: number;
  /** host-provided engine construction (keeps this module platform-agnostic) */
  createEngine: EngineFactory;
  /** host/environment description recorded in the report (browser UA + GPU, node version, ...) */
  env?: Record<string, unknown>;
  log?: (line: string) => void;
  signal?: AbortSignal;
  /** when > 0, yield between timed tokens every N ms so browser UIs stay responsive */
  yieldEveryMs?: number;
  onToken?: (info: { backend: Backend; ms: number; activeBytes: number; tel: Telemetry }) => void;
}

export interface Dist { mean: number; stdev: number; min: number; max: number; p50: number; p95: number; p99: number }
export interface BenchRecord {
  model: string; backend: Backend; split?: number | 'auto'; engine: string;
  /** hybrid auto only: where the load balancer ended up */
  scheduler?: { mode: string; split: number; switches: number; histogram: Record<number, number>; model: string };
  quant: string; layers: number; dModel: number; vocab: number; modelBytes: number; activeBytes: number;
  prefillTokPerSec?: number;
  decodeTokPerSec?: number;
  decodeMs?: Dist;
  /** effective weight-streaming bandwidth: activeBytes * decode tok/s */
  effectiveGBs?: number;
  repeatsTokPerSec?: number[];
  ffnSparsityPct?: number;
  loadMs?: number;
  gpuBufferBytes?: number; wasmMemoryBytes?: number;
  phases?: Record<string, { meanMs: number; count: number }>;
  profile?: ProfileResult;
  verify?: { maxAbsDiff: number; argmaxMatch: number; total: number; pass: boolean };
  error?: string;
}

export interface BenchReport {
  schema: number; timestamp: string; label: string;
  env: Record<string, unknown>;
  options: { promptTokens: number; decodeTokens: number; warmupTokens: number; repeats: number; profileTokens: number };
  records: BenchRecord[];
}

function dist(xs: number[]): Dist {
  const s = [...xs].sort((a, b) => a - b), n = s.length;
  const mean = s.reduce((a, b) => a + b, 0) / n;
  const q = (p: number): number => s[Math.min(n - 1, Math.floor(p * n))];
  return { mean, stdev: Math.sqrt(s.reduce((a, b) => a + (b - mean) ** 2, 0) / n), min: s[0], max: s[n - 1], p50: q(0.5), p95: q(0.95), p99: q(0.99) };
}

/** Bytes of weights streamed per generated token (everything except the embedding table, plus one embedding row). */
export function activeBytes(m: SilModel): number {
  const mb = (x: { f32: Float32Array | null; qs: Uint8Array | null; sc: Uint16Array | null }): number =>
    (x.f32?.byteLength ?? 0) + (x.qs?.byteLength ?? 0) + (x.sc?.byteLength ?? 0);
  let b = m.cfg.dModel * 4 + m.rmsFinal.byteLength + mb(m.head);
  for (const L of m.layers) {
    b += L.rmsAtt.byteLength + L.rmsFfn.byteLength + (L.rmsSubAtt?.byteLength ?? 0) + (L.rmsSubFfn?.byteLength ?? 0);
    b += mb(L.wq) + mb(L.wk) + mb(L.wv) + mb(L.wo) + mb(L.w1) + mb(L.w3) + mb(L.w2);
  }
  return b;
}

/** Deterministic pseudo-random token ids in [1, vocab). */
function tokens(n: number, vocab: number, seed: number): number[] {
  let s = seed >>> 0 || 1; const out: number[] = [];
  for (let i = 0; i < n; i++) { s ^= s << 13; s >>>= 0; s ^= s >>> 17; s ^= s << 5; s >>>= 0; out.push(1 + (s % (vocab - 1))); }
  return out;
}

async function verify(eng: Engine, ref: Ref): Promise<NonNullable<BenchRecord['verify']>> {
  eng.resetKv();
  let maxAbsDiff = 0, match = 0, scale = 1;
  for (let i = 0; i < ref.tokens.length; i++) {
    const r = await eng.forward(ref.tokens[i], i);
    for (let j = 0; j < r.logits.length; j++) {
      maxAbsDiff = Math.max(maxAbsDiff, Math.abs(r.logits[j] - ref.logits[i][j]));
      scale = Math.max(scale, Math.abs(ref.logits[i][j]));
    }
    if (r.token === ref.argmax[i]) match++;
    else { const s = [...ref.logits[i]].sort((a, b) => b - a); if (s[0] - s[1] < 1e-3 * scale) match++; } // near-tie flip
  }
  return { maxAbsDiff, argmaxMatch: match, total: ref.tokens.length, pass: maxAbsDiff <= 2e-3 * scale && match === ref.tokens.length };
}

export async function runBench(o: BenchOptions): Promise<BenchReport> {
  const log = o.log ?? ((l: string) => console.log(l));
  const promptTokens = o.promptTokens ?? 32, decodeTokens = o.decodeTokens ?? 64;
  const warmupTokens = o.warmupTokens ?? 8, repeats = o.repeats ?? 3, profileTokens = o.profileTokens ?? 4;
  const records: BenchRecord[] = [];

  for (const mi of o.models) {
    const model = parseSil(mi.sil), c = model.cfg;
    const jobs: { backend: Backend; split?: HybridSplit }[] = [];
    for (const b of o.backends) {
      if (b !== 'hybrid') { jobs.push({ backend: b }); continue; }
      if (c.nLayers < 2) continue;
      const hs = o.hybridSplits ?? 'auto';
      const splits: (number | 'auto')[] = hs === 'sweep' ? ['auto', ...Array.from({ length: c.nLayers - 1 }, (_, i) => i + 1)]
        : hs === 'auto' ? ['auto'] : hs.filter((s) => s === 'auto' || (s > 0 && s < c.nLayers));
      for (const s of splits) jobs.push({ backend: 'hybrid', split: s });
    }
    for (const job of jobs) {
      const rec: BenchRecord = {
        model: mi.name, backend: job.backend, split: job.split as number | 'auto' | undefined, engine: '',
        quant: QUANT_NAMES[c.quant], layers: c.nLayers, dModel: c.dModel, vocab: c.vocab,
        modelBytes: mi.sil.byteLength, activeBytes: activeBytes(model),
      };
      const tag = `${mi.name} / ${job.backend}${job.split !== undefined ? '@' + String(job.split) : ''}`;
      let eng: Engine | null = null;
      try {
        const tel = new Telemetry({ level: 'warn' });
        const t0 = performance.now();
        eng = await o.createEngine(job.backend, mi.sil, job.split, tel);
        rec.loadMs = performance.now() - t0; rec.engine = eng.name;
        const prompt = tokens(promptTokens, c.vocab, 1234);
        const maxPos = c.maxSeq - 1;
        const nDec = Math.min(decodeTokens, maxPos - promptTokens);
        if (nDec < 4) throw new Error(`max_seq_len ${c.maxSeq} too small for prompt ${promptTokens} + decode`);

        // warmup (pipeline compilation, JIT, caches)
        eng.resetKv();
        await eng.prefill(prompt.slice(0, Math.min(warmupTokens, promptTokens)), 0);
        for (let i = 0; i < warmupTokens && promptTokens + i < maxPos; i++) await eng.forward(prompt[i % prompt.length], i);

        const rates: number[] = [], prefillRates: number[] = [], allMs: number[] = [];
        let lastYield = performance.now();
        for (let r = 0; r < repeats; r++) {
          if (o.signal?.aborted) throw new Error('cancelled');
          eng.resetKv();
          let s = performance.now();
          await eng.prefill(prompt.slice(0, -1), 0);
          const preMs = performance.now() - s;
          prefillRates.push(1000 * (promptTokens - 1) / preMs);
          o.onToken?.({ backend: job.backend, ms: preMs, activeBytes: rec.activeBytes * (promptTokens - 1), tel });
          let tok = prompt[promptTokens - 1], pos = promptTokens - 1;
          const ms: number[] = [];
          for (let i = 0; i < nDec; i++) {
            if (o.signal?.aborted) throw new Error('cancelled');
            if (o.yieldEveryMs && performance.now() - lastYield >= o.yieldEveryMs) {
              await new Promise((res) => setTimeout(res, 0));
              lastYield = performance.now();
            }
            s = performance.now();
            const res = await eng.forward(tok, pos);
            const stepMs = performance.now() - s;
            ms.push(stepMs);
            o.onToken?.({ backend: job.backend, ms: stepMs, activeBytes: rec.activeBytes, tel });
            tok = res.token; pos++;
          }
          rates.push(1000 * ms.length / ms.reduce((a, b) => a + b, 0));
          allMs.push(...ms);
        }
        rec.decodeMs = dist(allMs);
        rec.decodeTokPerSec = rates.reduce((a, b) => a + b, 0) / rates.length;
        rec.repeatsTokPerSec = rates;
        rec.prefillTokPerSec = prefillRates.reduce((a, b) => a + b, 0) / prefillRates.length;
        rec.effectiveGBs = rec.activeBytes * rec.decodeTokPerSec / 1e9;
        rec.ffnSparsityPct = eng.ffnSparsity?.();
        rec.scheduler = eng.schedulerStats?.();
        const snap = tel.snapshot();
        rec.gpuBufferBytes = snap.gauges['gpu.buffer_bytes'] as number | undefined;
        rec.wasmMemoryBytes = snap.gauges['wasm.memory_bytes'] as number | undefined;
        rec.phases = Object.fromEntries(Object.entries(snap.phases).map(([k, v]) => [k, { meanMs: v.total / v.count, count: v.count }]));

        if (eng.profileToken && profileTokens > 0) {
          let acc: ProfileResult | null = null;
          eng.resetKv();
          await eng.prefill(prompt.slice(0, 15), 0);
          for (let i = 0; i < profileTokens; i++) {
            const p = await eng.profileToken(prompt[i], 15 + i);
            if (!acc) acc = p;
            else {
              acc.totalMs += p.totalMs;
              if (acc.gpuMs !== undefined && p.gpuMs !== undefined) acc.gpuMs += p.gpuMs;
              if (acc.cpuMs !== undefined && p.cpuMs !== undefined) acc.cpuMs += p.cpuMs;
              for (const [k, v] of Object.entries(p.byKind)) {
                const dst = (acc.byKind[k] ??= { ms: 0, count: v.count });
                dst.ms += v.ms;
              }
              p.perLayer.forEach((v, j) => { acc!.perLayer[j] = (acc!.perLayer[j] ?? 0) + v; });
            }
          }
          if (acc) { // mean per token
            acc.totalMs /= profileTokens;
            if (acc.gpuMs !== undefined) acc.gpuMs /= profileTokens;
            if (acc.cpuMs !== undefined) acc.cpuMs /= profileTokens;
            for (const v of Object.values(acc.byKind)) v.ms /= profileTokens;
            acc.perLayer = acc.perLayer.map((v) => v / profileTokens);
            rec.profile = acc;
          }
        }
        if (mi.ref) rec.verify = await verify(eng, mi.ref);
        log(`${tag}: decode ${rec.decodeTokPerSec.toFixed(1)} tok/s (p50 ${rec.decodeMs.p50.toFixed(2)} ms, p99 ${rec.decodeMs.p99.toFixed(2)} ms), prefill ${rec.prefillTokPerSec.toFixed(1)} tok/s, ${rec.effectiveGBs.toFixed(2)} GB/s${rec.verify ? `, verify ${rec.verify.pass ? 'OK' : 'FAIL'} (${rec.verify.maxAbsDiff.toExponential(1)})` : ''}`);
      } catch (e) {
        rec.error = e instanceof Error ? e.message : String(e);
        log(`${tag}: ERROR ${rec.error}`);
      } finally {
        eng?.destroy?.();
      }
      records.push(rec);
    }
  }
  return {
    schema: REPORT_SCHEMA, timestamp: new Date().toISOString(), label: '',
    env: o.env ?? {},
    options: { promptTokens, decodeTokens, warmupTokens, repeats, profileTokens },
    records,
  };
}
