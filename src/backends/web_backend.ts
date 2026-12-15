import type { SilConfig, SilInput } from '../core/web_silicon_format.js';
import type { Telemetry } from '../runtime/web_telemetry.js';

export type WebNnBackend = 'webnn-cpu' | 'webnn-gpu' | 'webnn-npu';
export type Backend = 'wasm' | 'webgpu' | 'hybrid' | WebNnBackend;

export function isWebNnBackend(b: string): b is WebNnBackend {
  return b === 'webnn-cpu' || b === 'webnn-gpu' || b === 'webnn-npu';
}

export function webNnDeviceType(b: WebNnBackend): 'cpu' | 'gpu' | 'npu' {
  return b === 'webnn-cpu' ? 'cpu' : b === 'webnn-gpu' ? 'gpu' : 'npu';
}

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

/** Format a millisecond duration with 0.001 ms (1 µs) precision for sub-10 ms steps. */
export function fmtProfileMs(ms: number): string {
  return ms < 10 ? ms.toFixed(3) : ms.toFixed(2);
}

/** Format a single-line decode profile (`[<TAG>-DECODE-PROF] pos=32 GPU=1.124ms | Emb=0.002 | ...`). */
export function formatDecodeProfile(tag: string, pos: number, p: ProfileResult): string {
  const parts = DECODE_PROF_KEYS.map((k) => `${k}=${fmtProfileMs(p.byKind[k]?.ms ?? 0)}`);
  const up = tag.toUpperCase();
  const unitLbl = up.includes('WEBNN-NPU') ? 'NPU' : up.includes('WASM') || up.includes('WEBNN-CPU') ? 'CPU' : 'GPU';
  const devSummary = p.gpuMs !== undefined && p.cpuMs !== undefined && p.gpuMs > 0 && p.cpuMs > 0 && !up.includes('WEBNN')
    ? `total=${fmtProfileMs(p.totalMs)}ms (GPU=${fmtProfileMs(p.gpuMs)} CPU=${fmtProfileMs(p.cpuMs)})`
    : `${unitLbl}=${fmtProfileMs(p.totalMs)}ms`;
  return `[${tag}-DECODE-PROF] pos=${pos} ${devSummary} | ${parts.join(' | ')}`;
}

/** Common interface of every execution mode (wasm / webgpu / hybrid / webnn). */
export interface Engine {
  name: string;
  cfg: SilConfig;
  tel?: Telemetry;
  resetKv(): void;
  forward(token: number, pos: number): Promise<ForwardResult>;
  /** Greedy single-step decode returning only the next token ID (avoids 16-512 KB logit readback/Worker copy). */
  forwardGreedy?(token: number, pos: number, recent?: Uint32Array, repPenalty?: number): Promise<number>;
  /** Multi-token greedy decode burst executing `steps` consecutive greedy tokens in one device submission / RPC. */
  forwardBurst?(token: number, startPos: number, steps: number): Promise<Int32Array>;
  prefill(tokens: ArrayLike<number>, start?: number): Promise<void>;
  ffnSparsity?(): number;
  /** hybrid only: load-balancer state (current split, switch count, time spent per split) */
  schedulerStats?(): { mode: string; split: number; switches: number; histogram: Record<number, number>; model: string };
  /** Run one token with per-op timing. Mutates KV at `pos` like a normal forward. */
  profileToken?(token: number, pos: number): Promise<ProfileResult>;
  /** Release GPU buffers / linear memory references when an engine is replaced. */
  destroy?(): void;
  /** Detach `token_emb` into a compact standalone table (FP16 above 64 MiB) so the caller's `.sil` buffer can be freed. */
  detachHostBuffer?(): unknown;
}

/** How a host creates an engine for a backend. Hosts (browser page, Node CLI) provide this so the
 * benchmark / parity code stays free of platform APIs. Accepts either an in-memory ArrayBuffer or a
 * range-sliced SilByteSource (enabling >2 GiB 1.7B–3B+ models without allocating a single multi-GB ArrayBuffer). */
export type EngineFactory = (backend: Backend, sil: SilInput, split?: HybridSplit, tel?: Telemetry) => Promise<Engine>;
