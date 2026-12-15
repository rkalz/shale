// Platform-agnostic token generation loop over any Engine (with CLI-aligned repetition penalty).
import type { Engine } from '../backends/web_backend.js';

export interface GenerateOptions {
  maxNew?: number;
  temperature?: number;
  topK?: number;
  repPenalty?: number;
  recentWindow?: number;
  eos?: number | null;
  signal?: AbortSignal;
  onPrefill?: (ms: number, nTokens: number) => void;
}
export interface GeneratedToken { token: number; logits?: Float32Array; pos: number }

const EMPTY_LOGITS = new Float32Array(0);

/** Greedy (temperature <= 0.01) or sampled generation with optional repetition penalty (e.g. 1.15). */
export async function* generate(eng: Engine, prompt: number[], opts: GenerateOptions = {}): AsyncGenerator<GeneratedToken> {
  const { maxNew = 64, temperature = 0, topK = 0, repPenalty = 1.0, recentWindow = 64, eos = null, signal, onPrefill } = opts;
  const c = eng.cfg;
  if (!prompt.length) throw new Error('empty prompt');
  eng.resetKv();
  const recent = prompt.slice(-recentWindow);
  if (prompt.length > 1) {
    const t0 = performance.now();
    await eng.prefill(prompt.slice(0, -1), 0);
    onPrefill?.(performance.now() - t0, prompt.length - 1);
  }
  const useFastGreedy = temperature <= 0.01 && typeof eng.forwardGreedy === 'function';
  let tok = prompt[prompt.length - 1], pos = prompt.length - 1;
  for (let i = 0; i < maxNew && pos < c.maxSeq; i++) {
    if (signal?.aborted) return;
    let next: number;
    let logits: Float32Array = EMPTY_LOGITS;
    if (useFastGreedy) {
      const uniqRecent = repPenalty > 1.0 && recent.length > 0 ? Uint32Array.from(new Set(recent)) : undefined;
      next = await eng.forwardGreedy!(tok, pos, uniqRecent, repPenalty);
    } else {
      const r = await eng.forward(tok, pos);
      logits = r.logits;
      next = (temperature > 0.01 || repPenalty > 1.0)
        ? sampleWithRepPenalty(r.logits, temperature, topK, repPenalty, recent)
        : r.token;
    }
    recent.push(next);
    if (recent.length > recentWindow) recent.shift();
    yield { token: next, logits, pos };
    if (eos !== null && next === eos) return;
    tok = next; pos++;
  }
}

function sampleWithRepPenalty(srcLogits: Float32Array, temp: number, topK: number, repPen: number, recent: number[]): number {
  const logits = repPen > 1.0 ? srcLogits.slice() : srcLogits;
  if (repPen > 1.0 && recent.length > 0) {
    const seen = new Set(recent);
    for (const r of seen) {
      if (r >= 0 && r < logits.length) logits[r] = logits[r] > 0 ? logits[r] / repPen : logits[r] * repPen;
    }
  }
  if (temp <= 0.01) {
    let best = 0, bv = logits[0];
    for (let i = 1; i < logits.length; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
  }
  const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  const n = topK > 0 ? Math.min(topK, idx.length) : idx.length;
  const mx = logits[idx[0]];
  let sum = 0; const p = new Float64Array(n);
  for (let i = 0; i < n; i++) { p[i] = Math.exp((logits[idx[i]] - mx) / temp); sum += p[i]; }
  let r = Math.random() * sum;
  for (let i = 0; i < n; i++) { r -= p[i]; if (r <= 0) return idx[i]; }
  return idx[0];
}
