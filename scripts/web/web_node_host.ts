// Node-specific host glue shared by the bench/parity CLIs: locates repo paths and builds engines.
// Supports both single-thread shale.wasm and SharedArrayBuffer multi-worker shale_mt.wasm under Node.
import { existsSync, readFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../../src/backends/web_registry.js';
import type { EngineFactory } from '../../src/backends/web_backend.js';

/** Compiled output lives in <repo>/build/web/js/scripts/web/. */
export const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../../..');
export const wasmPath = path.join(repoRoot, 'build/web/shale.wasm');
export const wasmMtPath = path.join(repoRoot, 'build/web/shale_mt.wasm');
export const kernelsPath = path.join(repoRoot, 'kernels/webgpu_infer.wgsl');

export function nodeEngineFactory(opts: { threads?: number | 'auto' } = {}): EngineFactory {
  const wasm = readFileSync(wasmPath);
  const wasmMt = existsSync(wasmMtPath) ? readFileSync(wasmMtPath) : null;
  return (backend, sil, split, telemetry) => createEngine({
    backend, sil, wasm, wasmMt, threads: opts.threads, split, telemetry,
  });
}

export function nodeEnv(): Record<string, unknown> {
  const threads = typeof os.availableParallelism === 'function' ? os.availableParallelism() : os.cpus().length;
  return { userAgent: `node ${process.version}`, platform: process.platform, arch: process.arch, hardwareConcurrency: threads };
}

export function readArrayBuffer(p: string): ArrayBuffer {
  const b = readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
}
