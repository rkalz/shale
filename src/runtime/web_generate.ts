// Platform-agnostic token generation loop over any Engine.
import type { Engine } from '../backends/web_backend.js';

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
