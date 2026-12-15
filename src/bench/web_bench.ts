// Platform-agnostic benchmark / profiling harness (no DOM, Node or GPU APIs; hosts inject engines + env).
// Benchmark / profiling harness: the web analogue of `shale --bench`, `--bench-shapes`, `--verify` and `--profile`.
// Supports both in-memory ArrayBuffers and range-streamed SilByteSource (>2 GiB 1.7B–3.2B+ models).
import { isWebNnBackend, type Backend, type Engine, type EngineFactory, type HybridSplit, type ProfileResult } from '../backends/web_backend.js';
import { Telemetry } from '../runtime/web_telemetry.js';
import {
  activeBytesFromConfig, COMPACT_EMB_THRESHOLD_BYTES, isSilByteSource, parseSil, readSilConfig,
  FLAG, QUANT, QUANT_NAMES,
  type SilInput, type SilModel,
} from '../core/web_silicon_format.js';

export const REPORT_SCHEMA = 1;

export interface Ref { tokens: number[]; argmax: number[]; logits: number[][] }

export interface ModelInput {
  name: string;
  sil?: SilInput;
  ref?: Ref;
  /** Lazy loader so multi-model suites stream & benchmark one .sil buffer/source in memory at a time. */
  load?: () => Promise<{ sil: SilInput; ref?: Ref }>;
  promptTokens?: number;
  decodeTokens?: number;
  warmupTokens?: number;
}

/** Canonical 6-scale pretrained model suite spanning 2M -> 1.1B across T158 & Q4_0 (+ 1.7B / 3B when present via 'extended' / 'all'). */
export const CANONICAL_MODEL_SUITE = [
  'shale_2m_8k_muon_best_t158',
  'shale_13m_15k_best_t158',
  'shale_25m_organic_v3_sft_t158',
  'smollm2_135m_q4',
  'smollm2_360m_q4',
  'tinyllama_1b_q4',
] as const;

/** Extended 7+-scale pretrained suite automatically including SmolLM2-1.7B & Hermes-3-Llama-3.2-3B when fetched. */
export const EXTENDED_MODEL_SUITE = [
  ...CANONICAL_MODEL_SUITE,
  'smollm2_1_7b_q4',
  'hermes3_llama3_2_3b_q4',
] as const;

/** Fast Shale-native T158 release suite (2M / 13M 4K / 13M 8K / 25M). */
export const SHALE_RELEASE_SUITE = [
  'shale_2m_8k_muon_best_t158',
  'shale_13m_15k_best_t158',
  'shale_13m_organic_v3_8k_sft_t158',
  'shale_25m_organic_v3_sft_t158',
] as const;

export type SuitePreset = 'canonical' | 'extended' | 'shale' | 'all';

/** Resolve and size-sort a multi-model suite preset against the models available in manifest/disk. */
export function resolveSuiteModels(preset: SuitePreset, available: { name: string; bytes?: number }[]): string[] {
  const byName = new Map(available.map((m) => [m.name.replace(/\.sil$/, ''), m.bytes ?? 0]));
  const pick = (want: readonly string[]): string[] => want.filter((n) => byName.has(n));
  if (preset === 'canonical') {
    const got = pick(CANONICAL_MODEL_SUITE);
    if (got.length > 0) return got;
  }
  if (preset === 'extended') {
    const got = pick(EXTENDED_MODEL_SUITE);
    if (got.length > 0) return got;
  }
  if (preset === 'shale') {
    const got = pick(SHALE_RELEASE_SUITE);
    if (got.length > 0) return got;
  }
  return [...byName.entries()]
    .sort((a, b) => (a[1] - b[1]) || a[0].localeCompare(b[0]))
    .map(([name]) => name);
}

/** Industry Small-LLM synthetic benchmark shapes (mirrors `cmd_bench_shapes` in `src/bench/bench.c` + SmolLM2-1.7B). */
export interface IndustryShapeSpec {
  name: string;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  dFf: number;
  vocab: number;
  quants: number[];
  flags?: number;
  tier: 'core' | 'industry';
}

export const INDUSTRY_BENCH_SHAPES: IndustryShapeSpec[] = [
  { name: 'Shale-2M',       dModel: 160,  nLayers: 4,  nHeads: 5,  nKvHeads: 1,  headDim: 32,  dFf: 480,   vocab: 4096,   quants: [QUANT.T158],             tier: 'core' },
  { name: 'Shale-13M',      dModel: 320,  nLayers: 10, nHeads: 10, nKvHeads: 2,  headDim: 32,  dFf: 960,   vocab: 4096,   quants: [QUANT.T158],             tier: 'core' },
  { name: 'Shale-25M',      dModel: 448,  nLayers: 12, nHeads: 14, nKvHeads: 2,  headDim: 32,  dFf: 1280,  vocab: 4096,   quants: [QUANT.T158],             tier: 'core' },
  { name: 'SmolLM2-135M',   dModel: 576,  nLayers: 30, nHeads: 9,  nKvHeads: 3,  headDim: 64,  dFf: 1536,  vocab: 49152,  quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'core' },
  { name: 'SmolLM2-360M',   dModel: 960,  nLayers: 32, nHeads: 15, nKvHeads: 5,  headDim: 64,  dFf: 2560,  vocab: 49152,  quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'core' },
  { name: 'Qwen2.5-0.5B',   dModel: 896,  nLayers: 24, nHeads: 14, nKvHeads: 2,  headDim: 64,  dFf: 4864,  vocab: 151936, quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'industry' },
  { name: 'TinyLlama-1.1B', dModel: 2048, nLayers: 22, nHeads: 32, nKvHeads: 4,  headDim: 64,  dFf: 5632,  vocab: 32000,  quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'industry' },
  { name: 'Qwen2.5-1.5B',   dModel: 1536, nLayers: 28, nHeads: 12, nKvHeads: 2,  headDim: 128, dFf: 8960,  vocab: 151936, quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'industry' },
  { name: 'SmolLM2-1.7B',   dModel: 2048, nLayers: 24, nHeads: 32, nKvHeads: 32, headDim: 64,  dFf: 8192,  vocab: 49152,  quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'industry' },
  { name: 'Llama-3.2-3B',   dModel: 3072, nLayers: 28, nHeads: 24, nKvHeads: 8,  headDim: 128, dFf: 8192,  vocab: 128256, quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'industry' },
  { name: 'Mistral-7B',     dModel: 4096, nLayers: 32, nHeads: 32, nKvHeads: 8,  headDim: 128, dFf: 14336, vocab: 32000,  quants: [QUANT.T158, QUANT.Q4_0], flags: FLAG.SILU, tier: 'industry' },
];

export interface ShapeFootprint {
  paramsM: number;
  embBytes: number;
  activeBytes: number;
  kvBytes: number;
  silBytes: number;
  maxGpuBindingBytes: number;
  wasmTotalBytes: number;
}

/** Compute exact parameter count and memory/buffer requirements prior to allocating synthetic weights. */
export function estimateShapeFootprint(sp: IndustryShapeSpec, quant: number, maxSeq = 64): ShapeFootprint {
  const qDim = sp.nHeads * sp.headDim, kvDim = sp.nKvHeads * sp.headDim;
  const perLayerParams = 2 * sp.dModel + 2 * sp.dModel * qDim + 2 * sp.dModel * kvDim + 3 * sp.dModel * sp.dFf;
  const paramsM = (sp.vocab * sp.dModel + sp.nLayers * perLayerParams + sp.dModel) / 1e6;

  const matBytes = (rows: number, cols: number): { qs: number; sc: number; tot: number } => {
    if (quant === QUANT.FP32) { const b = rows * cols * 4; return { qs: b, sc: 0, tot: b }; }
    const blk = quant === QUANT.Q4_0 ? 32 : 80;
    const pcols = Math.ceil(cols / blk) * blk;
    const nb = pcols / blk;
    const qs = rows * (quant === QUANT.Q4_0 ? pcols / 2 : nb * 16);
    const sc = rows * nb * 2;
    return { qs, sc, tot: qs + sc };
  };

  const embBytes = sp.vocab * sp.dModel * 4;
  const head = matBytes(sp.vocab, sp.dModel);
  const wq = matBytes(qDim, sp.dModel), wk = matBytes(kvDim, sp.dModel), wv = matBytes(kvDim, sp.dModel), wo = matBytes(sp.dModel, qDim);
  const w1 = matBytes(sp.dFf, sp.dModel), w3 = matBytes(sp.dFf, sp.dModel), w2 = matBytes(sp.dModel, sp.dFf);
  const layerWeightBytes = sp.dModel * 8 + wq.tot + wk.tot + wv.tot + wo.tot + w1.tot + w3.tot + w2.tot;
  const active = sp.dModel * 4 + sp.dModel * 4 + head.tot + sp.nLayers * layerWeightBytes;
  const silBytes = 64 + embBytes + sp.dModel * 4 + head.tot + sp.nLayers * layerWeightBytes;
  const kvSingle = sp.nLayers * maxSeq * kvDim * 4;
  const kvBytes = kvSingle * 2;
  // Note: head.qs / wo.qs / w2.qs auto-chunk across rows when > maxStorageBufferBindingSize; w1.qs & kvSingle (or kvSingle/2 in FP16) are unsplit
  const kvMinSingle = (sp.headDim & 1) === 0 ? Math.ceil(kvSingle / 2) : kvSingle;
  const maxGpuBindingBytes = Math.max(w1.qs, (wq.qs + wk.qs + wv.qs), kvMinSingle, sp.vocab * 4);
  const wasmTotalBytes = silBytes + kvBytes + (sp.vocab + sp.dFf * 4 + sp.dModel * 6) * 4 + 8 * 1024 * 1024;
  return { paramsM, embBytes, activeBytes: active, kvBytes, silBytes, maxGpuBindingBytes, wasmTotalBytes };
}

export interface BenchOptions {
  models: ModelInput[];
  backends: Backend[];
  hybridSplits?: 'auto' | 'sweep' | (number | 'auto')[];
  promptTokens?: number;
  decodeTokens?: number;
  warmupTokens?: number;
  repeats?: number;
  profileTokens?: number;
  adaptiveTokens?: boolean;
  verifyAgainstWasm?: boolean;
  createEngine: EngineFactory;
  env?: Record<string, unknown>;
  log?: (line: string) => void;
  signal?: AbortSignal;
  yieldEveryMs?: number;
  onToken?: (info: { backend: Backend; ms: number; activeBytes: number; tel: Telemetry }) => void;
  onModelStart?: (name: string, index: number, total: number) => void;
  onRecord?: (rec: BenchRecord, allSoFar: BenchRecord[]) => void;
}

export interface Dist { mean: number; stdev: number; min: number; max: number; p50: number; p95: number; p99: number }
export interface BenchRecord {
  model: string; backend: Backend; split?: number | 'auto'; engine: string;
  scheduler?: { mode: string; split: number; switches: number; histogram: Record<number, number>; model: string };
  quant: string; layers: number; dModel: number; vocab: number; modelBytes: number; activeBytes: number;
  prefillTokPerSec?: number;
  decodeTokPerSec?: number;
  burstTokPerSec?: number;
  decodeMs?: Dist;
  effectiveGBs?: number;
  repeatsTokPerSec?: number[];
  ffnSparsityPct?: number;
  loadMs?: number;
  gpuBufferBytes?: number; wasmMemoryBytes?: number; wasmPoolThreads?: number; webnnBufferBytes?: number;
  phases?: Record<string, { meanMs: number; count: number }>;
  profile?: ProfileResult;
  verify?: { maxAbsDiff: number; argmaxMatch: number; total: number; pass: boolean };
  error?: string;
}

export interface BenchReport {
  schema: number; timestamp: string; label: string;
  env: Record<string, unknown>;
  options: { promptTokens: number; decodeTokens: number; warmupTokens: number; repeats: number; profileTokens: number; adaptiveTokens?: boolean };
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

async function captureRefFromEngine(eng: Engine, vocab: number, maxSeq: number): Promise<Ref> {
  const n = Math.min(12, maxSeq - 2);
  const toks = tokens(n, vocab, 4242);
  eng.resetKv();
  const argmax: number[] = [];
  const logits: number[][] = [];
  for (let i = 0; i < n; i++) {
    const r = await eng.forward(toks[i], i);
    argmax.push(r.token);
    logits.push(Array.from(r.logits));
  }
  return { tokens: toks, argmax, logits };
}

async function verify(eng: Engine, ref: Ref, tolRel = 2e-3): Promise<NonNullable<BenchRecord['verify']>> {
  eng.resetKv();
  let maxAbsDiff = 0, match = 0, scale = 1;
  for (let i = 0; i < ref.tokens.length; i++) {
    const r = await eng.forward(ref.tokens[i], i);
    for (let j = 0; j < r.logits.length; j++) {
      maxAbsDiff = Math.max(maxAbsDiff, Math.abs(r.logits[j] - ref.logits[i][j]));
      scale = Math.max(scale, Math.abs(ref.logits[i][j]));
    }
    if (r.token === ref.argmax[i]) match++;
    else { const s = [...ref.logits[i]].sort((a, b) => b - a); if (s[0] - s[1] < 1.5 * tolRel * scale) match++; }
  }
  return { maxAbsDiff, argmaxMatch: match, total: ref.tokens.length, pass: maxAbsDiff <= tolRel * scale && match === ref.tokens.length };
}

function chooseTokenBudget(
  activeB: number,
  backend: Backend,
  maxSeq: number,
  basePrompt: number,
  baseDecode: number,
  baseWarmup: number,
  adaptive: boolean,
): { prompt: number; decode: number; warmup: number } {
  let prompt = basePrompt, decode = baseDecode, warmup = baseWarmup;
  if (adaptive) {
    const mb = activeB / 1048576;
    const isCpuBound = backend === 'wasm';
    if (mb > 800) {
      prompt = isCpuBound ? Math.min(prompt, 6) : Math.min(prompt, 16);
      decode = isCpuBound ? Math.min(decode, 6) : Math.min(decode, 12);
      warmup = 1;
    } else if (mb > 250) {
      prompt = isCpuBound ? Math.min(prompt, 6) : Math.min(prompt, 16);
      decode = isCpuBound ? Math.min(decode, 6) : Math.min(decode, 18);
      warmup = isCpuBound ? 1 : Math.min(warmup, 2);
    } else if (mb > 100) {
      prompt = isCpuBound ? Math.min(prompt, 8) : Math.min(prompt, 16);
      decode = isCpuBound ? Math.min(decode, 10) : Math.min(decode, 24);
      warmup = isCpuBound ? 1 : Math.min(warmup, 3);
    } else if (mb > 25) {
      prompt = isCpuBound ? Math.min(prompt, 10) : Math.min(prompt, 16);
      decode = isCpuBound ? Math.min(decode, 14) : Math.min(decode, 28);
      warmup = Math.min(warmup, 3);
    }
  }
  prompt = Math.max(2, Math.min(prompt, Math.floor(maxSeq / 3)));
  decode = Math.max(4, Math.min(decode, maxSeq - prompt - 1));
  warmup = Math.max(1, Math.min(warmup, prompt, maxSeq - prompt - 1));
  return { prompt, decode, warmup };
}

export async function runBench(o: BenchOptions): Promise<BenchReport> {
  const log = o.log ?? ((l: string) => console.log(l));
  const promptTokens = o.promptTokens ?? 32, decodeTokens = o.decodeTokens ?? 64;
  const warmupTokens = o.warmupTokens ?? 8, repeats = o.repeats ?? 3, profileTokens = o.profileTokens ?? 4;
  const adaptive = o.adaptiveTokens === true;
  const records: BenchRecord[] = [];

  for (let mIdx = 0; mIdx < o.models.length; mIdx++) {
    if (o.signal?.aborted) throw new Error('cancelled');
    const mi = o.models[mIdx];
    o.onModelStart?.(mi.name, mIdx, o.models.length);

    let silIn: SilInput;
    let modelRef: Ref | undefined = mi.ref;
    try {
      if (mi.sil) {
        silIn = mi.sil;
      } else if (mi.load) {
        const loaded = await mi.load();
        silIn = loaded.sil;
        if (loaded.ref) modelRef = loaded.ref;
      } else {
        throw new Error(`ModelInput "${mi.name}" missing sil buffer/source and load() callback`);
      }
    } catch (e) {
      const errMsg = e instanceof Error ? e.message : String(e);
      const errRec: BenchRecord = {
        model: mi.name, backend: o.backends[0] ?? 'wasm', engine: '',
        quant: '?', layers: 0, dModel: 0, vocab: 0, modelBytes: 0, activeBytes: 0, error: errMsg,
      };
      log(`${mi.name}: ERROR loading model — ${errMsg}`);
      records.push(errRec);
      o.onRecord?.(errRec, records);
      continue;
    }

    const c = isSilByteSource(silIn) ? await readSilConfig(silIn) : parseSil(silIn).cfg;
    const actBytes = activeBytesFromConfig(c);
    let wasmCapturedRef: Ref | undefined;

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
      if (o.signal?.aborted) throw new Error('cancelled');
      const rec: BenchRecord = {
        model: mi.name, backend: job.backend, split: job.split as number | 'auto' | undefined, engine: '',
        quant: QUANT_NAMES[c.quant], layers: c.nLayers, dModel: c.dModel, vocab: c.vocab,
        modelBytes: silIn.byteLength, activeBytes: actBytes,
      };
      const tag = `${mi.name} / ${job.backend}${job.split !== undefined ? '@' + String(job.split) : ''}`;
      let eng: Engine | null = null;
      try {
        const tel = new Telemetry({ level: 'warn' });
        const t0 = performance.now();
        eng = await o.createEngine(job.backend, silIn, job.split, tel);
        rec.loadMs = performance.now() - t0; rec.engine = eng.name;

        const budget = chooseTokenBudget(
          actBytes,
          job.backend,
          c.maxSeq,
          mi.promptTokens ?? promptTokens,
          mi.decodeTokens ?? decodeTokens,
          mi.warmupTokens ?? warmupTokens,
          adaptive && mi.decodeTokens === undefined,
        );
        const pTok = budget.prompt;
        const nDec = budget.decode;
        const wTok = budget.warmup;
        const prompt = tokens(pTok, c.vocab, 1234);
        const maxPos = c.maxSeq - 1;
        if (nDec < 4) throw new Error(`max_seq_len ${c.maxSeq} too small for prompt ${pTok} + decode`);

        eng.resetKv();
        await eng.prefill(prompt.slice(0, Math.min(wTok, pTok)), 0);
        for (let i = 0; i < wTok && pTok + i < maxPos; i++) {
          if (eng.forwardGreedy) await eng.forwardGreedy(prompt[i % prompt.length], i);
          else await eng.forward(prompt[i % prompt.length], i);
        }

        const rates: number[] = [], prefillRates: number[] = [], allMs: number[] = [];
        let lastYield = performance.now();
        for (let r = 0; r < repeats; r++) {
          if (o.signal?.aborted) throw new Error('cancelled');
          eng.resetKv();
          let s = performance.now();
          await eng.prefill(prompt.slice(0, -1), 0);
          const preMs = performance.now() - s;
          prefillRates.push(1000 * (pTok - 1) / preMs);
          o.onToken?.({ backend: job.backend, ms: preMs, activeBytes: rec.activeBytes * (pTok - 1), tel });
          let tok = prompt[pTok - 1], pos = pTok - 1;
          const ms: number[] = [];
          for (let i = 0; i < nDec; i++) {
            if (o.signal?.aborted) throw new Error('cancelled');
            if (o.yieldEveryMs && performance.now() - lastYield >= o.yieldEveryMs) {
              await new Promise((res) => setTimeout(res, 0));
              lastYield = performance.now();
            }
            s = performance.now();
            const nextTok = eng.forwardGreedy
              ? await eng.forwardGreedy(tok, pos)
              : (await eng.forward(tok, pos)).token;
            const stepMs = performance.now() - s;
            ms.push(stepMs);
            o.onToken?.({ backend: job.backend, ms: stepMs, activeBytes: rec.activeBytes, tel });
            tok = nextTok; pos++;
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
        rec.wasmPoolThreads = snap.gauges['wasm.pool_threads'] as number | undefined;
        rec.webnnBufferBytes = snap.gauges['webnn.buffer_bytes'] as number | undefined;
        rec.phases = Object.fromEntries(Object.entries(snap.phases).map(([k, v]) => [k, { meanMs: v.total / v.count, count: v.count }]));

        if (eng.profileToken && profileTokens > 0) {
          let acc: ProfileResult | null = null;
          const profPre = Math.min(15, pTok - 1, c.maxSeq - profileTokens - 2);
          eng.resetKv();
          if (profPre > 0) await eng.prefill(prompt.slice(0, profPre), 0);
          for (let i = 0; i < profileTokens; i++) {
            const p = await eng.profileToken(prompt[i % prompt.length], profPre + i);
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
          if (acc) {
            acc.totalMs /= profileTokens;
            if (acc.gpuMs !== undefined) acc.gpuMs /= profileTokens;
            if (acc.cpuMs !== undefined) acc.cpuMs /= profileTokens;
            for (const v of Object.values(acc.byKind)) v.ms /= profileTokens;
            acc.perLayer = acc.perLayer.map((v) => v / profileTokens);
            rec.profile = acc;
          }
        }

        const isFp16Runtime = isWebNnBackend(job.backend) || rec.engine.includes('kv-fp16') || (c.vocab * c.dModel * 4 > COMPACT_EMB_THRESHOLD_BYTES);
        const verTol = isWebNnBackend(job.backend) && c.quant !== QUANT.FP32 ? 6.5e-2 : (isFp16Runtime ? 1.5e-2 : 2e-3);
        if (modelRef) {
          rec.verify = await verify(eng, modelRef, verTol);
        } else if (o.verifyAgainstWasm) {
          if (job.backend === 'wasm') {
            wasmCapturedRef = await captureRefFromEngine(eng, c.vocab, c.maxSeq);
          } else if (wasmCapturedRef) {
            rec.verify = await verify(eng, wasmCapturedRef, verTol);
          }
        }

        if (eng.forwardBurst && actBytes <= 32 * 1048576 && pTok + 32 < c.maxSeq) {
          const burstK = 8;
          const burstRounds = Math.max(2, Math.min(4, Math.floor(nDec / burstK)));
          eng.resetKv();
          await eng.prefill(prompt.slice(0, -1), 0);
          await eng.forwardBurst(prompt[pTok - 1], pTok - 1, burstK);
          eng.resetKv();
          await eng.prefill(prompt.slice(0, -1), 0);
          let bTok = prompt[pTok - 1], bPos = pTok - 1, bTotalMs = 0;
          for (let br = 0; br < burstRounds; br++) {
            const bs0 = performance.now();
            const chunk = await eng.forwardBurst(bTok, bPos, burstK);
            bTotalMs += performance.now() - bs0;
            bTok = chunk[chunk.length - 1];
            bPos += burstK;
          }
          rec.burstTokPerSec = (1000 * burstRounds * burstK) / Math.max(1e-4, bTotalMs);
        }

        const burstStr = rec.burstTokPerSec ? `, burst8 ${rec.burstTokPerSec.toFixed(1)} tok/s` : '';
        log(`${tag}: decode ${rec.decodeTokPerSec.toFixed(1)} tok/s${burstStr} (p50 ${rec.decodeMs.p50.toFixed(2)} ms, p99 ${rec.decodeMs.p99.toFixed(2)} ms), prefill ${rec.prefillTokPerSec.toFixed(1)} tok/s, ${rec.effectiveGBs.toFixed(2)} GB/s${rec.verify ? `, verify ${rec.verify.pass ? 'OK' : 'FAIL'} (${rec.verify.maxAbsDiff.toExponential(1)})` : ''}`);
      } catch (e) {
        rec.error = e instanceof Error ? e.message : String(e);
        log(`${tag}: ERROR ${rec.error}`);
      } finally {
        eng?.destroy?.();
      }
      records.push(rec);
      o.onRecord?.(rec, records);
    }
  }
  return {
    schema: REPORT_SCHEMA, timestamp: new Date().toISOString(), label: '',
    env: o.env ?? {},
    options: { promptTokens, decodeTokens, warmupTokens, repeats, profileTokens, adaptiveTokens: adaptive || undefined },
    records,
  };
}
