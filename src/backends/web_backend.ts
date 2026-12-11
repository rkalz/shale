import type { SilConfig } from '../core/web_silicon_format.js';
import type { Telemetry } from '../runtime/web_telemetry.js';

export type Backend = 'wasm' | 'webgpu' | 'hybrid';

/** Hybrid dispatch: 'auto' = runtime load balancer; number = fixed GPU layer count; number[] = per-position schedule (tests). */
export type HybridSplit = number | 'auto' | number[];

export interface ForwardResult { token: number; logits: Float32Array }

export const DECODE_PROF_KEYS = ['Emb', 'RMS', 'Wqkv', 'RoPE', 'Attn', 'Wo', 'FFN', 'W2', 'LMH', 'Arg'] as const;
export type DecodeProfKey = (typeof DECODE_PROF_KEYS)[number];

/** Per-kernel-category and per-layer time for one token (standard Shale 10-bucket `[DECODE-PROF]` keys). */
export interface ProfileResult {
  /** 'gpu-timestamp' (GPU-side clock), 'gpu-wallclock', 'cpu-wallclock', or 'gpu-timestamp+cpu-wallclock' */
  method: string;
  byKind: Record<string, { ms: number; count: number }>;
  perLayer: number[];
  totalMs: number;
  gpuMs?: number;
  cpuMs?: number;
  split?: number;
}

/** Format a single-line decode profile (`[<TAG>-DECODE-PROF] pos=32 GPU=1.12ms | Emb=...`). */
export function formatDecodeProfile(tag: string, pos: number, p: ProfileResult): string {
  const parts = DECODE_PROF_KEYS.map((k) => `${k}=${(p.byKind[k]?.ms ?? 0).toFixed(2)}`);
  const devSummary = p.gpuMs !== undefined && p.cpuMs !== undefined && p.gpuMs > 0 && p.cpuMs > 0
    ? `total=${p.totalMs.toFixed(2)}ms (GPU=${p.gpuMs.toFixed(2)} CPU=${p.cpuMs.toFixed(2)})`
    : `${tag.includes('WASM') ? 'CPU' : 'GPU'}=${p.totalMs.toFixed(2)}ms`;
  return `[${tag}-DECODE-PROF] pos=${pos} ${devSummary} | ${parts.join(' | ')}`;
}

/** Common interface of every execution mode (wasm / webgpu / hybrid). */
export interface Engine {
  name: string;
  cfg: SilConfig;
  tel?: Telemetry;
  resetKv(): void;
  forward(token: number, pos: number): Promise<ForwardResult>;
  prefill(tokens: ArrayLike<number>, start?: number): Promise<void>;
  ffnSparsity?(): number;
  /** hybrid only: load-balancer state (current split, switch count, time spent per split) */
  schedulerStats?(): { mode: string; split: number; switches: number; histogram: Record<number, number>; model: string };
  /** Run one token with per-op timing. Mutates KV at `pos` like a normal forward. */
  profileToken?(token: number, pos: number): Promise<ProfileResult>;
  /** Release GPU buffers / linear memory references when an engine is replaced. */
  destroy?(): void;
}

/** How a host creates an engine for a backend. Hosts (browser page, Node CLI) provide this so the
 * benchmark / parity code stays free of platform APIs. */
export type EngineFactory = (backend: Backend, sil: ArrayBuffer, split: HybridSplit | undefined, tel: Telemetry) => Promise<Engine>;
