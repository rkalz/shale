import type { SilConfig } from '../core/web_silicon_format.js';
import type { Telemetry } from '../runtime/web_telemetry.js';

export type Backend = 'wasm' | 'webgpu' | 'hybrid';

export interface ForwardResult { token: number; logits: Float32Array }

/** Per-kernel-kind and per-layer time for one token (the web analogue of `--profile`). */
export interface ProfileResult {
  /** 'gpu-timestamp' (GPU-side clock), 'gpu-wallclock' (submit+wait per op, includes overhead), or 'cpu-wallclock' */
  method: string;
  byKind: Record<string, { ms: number; count: number }>;
  perLayer: number[];
  totalMs: number;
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
  /** Run one token with per-op timing. Mutates KV at `pos` like a normal forward. */
  profileToken?(token: number, pos: number): Promise<ProfileResult>;
}

/** How a host creates an engine for a backend. Hosts (browser page, Node CLI) provide this so the
 * benchmark / parity code stays free of platform APIs. */
export type EngineFactory = (backend: Backend, sil: ArrayBuffer, split: number | undefined, tel: Telemetry) => Promise<Engine>;
