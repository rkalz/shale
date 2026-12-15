// Node-specific host glue shared by the bench/parity CLIs: locates repo paths and builds engines.
// Supports both single-thread shale.wasm and SharedArrayBuffer multi-worker shale_mt.wasm under Node,
// plus 64-bit FileHandle range-streaming (`SilByteSource`) for large (>64 MiB / >2 GiB) .sil models.
import { existsSync, readFileSync, statSync } from 'node:fs';
import { open, type FileHandle } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createEngine } from '../../src/backends/web_registry.js';
import type { EngineFactory } from '../../src/backends/web_backend.js';
import type { SilByteSource, SilInput } from '../../src/core/web_silicon_format.js';

/** Compiled output lives in <repo>/build/web/js/scripts/web/. */
export const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../../../..');
export const wasmPath = path.join(repoRoot, 'build/web/shale.wasm');
export const wasmMtPath = path.join(repoRoot, 'build/web/shale_mt.wasm');
export const kernelsPath = path.join(repoRoot, 'kernels/webgpu_infer.wgsl');

export function nodeEngineFactory(opts: {
  threads?: number | 'auto';
  kvFp16?: boolean | 'auto';
  maxBindingBytes?: number;
} = {}): EngineFactory {
  const wasm = readFileSync(wasmPath);
  const wasmMt = existsSync(wasmMtPath) ? readFileSync(wasmMtPath) : null;
  return (backend, sil, split, telemetry) => createEngine({
    backend, sil, wasm, wasmMt,
    threads: opts.threads,
    kvFp16: opts.kvFp16,
    maxBindingBytes: opts.maxBindingBytes,
    split, telemetry,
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

/**
 * Load a `.sil` file as an `ArrayBuffer` when `<= streamThresholdBytes` (default 64 MiB), or as a
 * 64-bit `FileHandle`-backed `SilByteSource` above 64 MiB (bypassing Node's 2 GiB `readFileSync` limit).
 */
export function silInputFromFile(p: string, streamThresholdBytes = 64 * 1024 * 1024): SilInput {
  const size = statSync(p).size;
  if (size <= streamThresholdBytes) return readArrayBuffer(p);
  const src: SilByteSource = {
    byteLength: size,
    async sliceBytes(offset: number, length: number): Promise<ArrayBuffer> {
      const s = Math.max(0, Math.min(size, offset));
      const e = Math.max(s, Math.min(size, offset + length));
      const n = e - s;
      if (n <= 0) return new ArrayBuffer(0);
      const ab = new ArrayBuffer(n);
      const view = new Uint8Array(ab);
      let fh: FileHandle | null = null;
      try {
        fh = await open(p, 'r');
        let got = 0;
        while (got < n) {
          const r = await fh.read(view, got, n - got, s + got);
          if (r.bytesRead <= 0) break;
          got += r.bytesRead;
        }
        if (got !== n) throw new Error(`silInputFromFile: short read ${got}/${n} at offset ${s} in ${p}`);
      } finally {
        await fh?.close();
      }
      return ab;
    },
  };
  return src;
}
