// Node-specific host glue shared by the bench/parity CLIs: locates repo paths and builds engines.
// Only the WASM backend can run under Node (no WebGPU); GPU modes go through browser_runner.ts.
import { readFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../../src/backends/web_registry.js';
import type { EngineFactory } from '../../src/backends/web_backend.js';

/** Compiled output lives in <repo>/build/web/js/scripts/web/. */
export const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../../..');
export const wasmPath = path.join(repoRoot, 'build/web/shale.wasm');
export const kernelsPath = path.join(repoRoot, 'kernels/webgpu_infer.wgsl');

export function nodeEngineFactory(): EngineFactory {
  const wasm = readFileSync(wasmPath);
  return (backend, sil, split, telemetry) => createEngine({ backend, sil, wasm, split, telemetry });
}

export function nodeEnv(): Record<string, unknown> {
  const threads = typeof os.availableParallelism === 'function' ? os.availableParallelism() : os.cpus().length;
  return { userAgent: `node ${process.version}`, platform: process.platform, arch: process.arch, hardwareConcurrency: threads };
}

export function readArrayBuffer(p: string): ArrayBuffer {
  const b = readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
}
