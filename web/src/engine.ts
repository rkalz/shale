import type { SilConfig } from './shale_format.js';
import type { Telemetry } from './shale_telemetry.js';

export interface ForwardResult { token: number; logits: Float32Array }

/** Common interface of every execution mode (wasm / webgpu / hybrid). */
export interface Engine {
  name: string;
  cfg: SilConfig;
  tel?: Telemetry;
  resetKv(): void;
  forward(token: number, pos: number): Promise<ForwardResult>;
  prefill(tokens: ArrayLike<number>, start?: number): Promise<void>;
  ffnSparsity?(): number;
}
