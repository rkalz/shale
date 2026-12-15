// Browser host glue shared by the UI pages: subpath-safe asset URLs (works both at `/` and under
// GitHub Pages project subpaths such as `/shale/`) and engine construction.
import { createEngine } from '../../backends/web_registry.js';
import { requestDevice } from '../../backends/webgpu/webgpu_device.js';
import type { EngineFactory } from '../../backends/web_backend.js';

// Compiled module always lives at `<site-root>/build/web/js/src/ui/web/web_host.js` (6 levels deep).
export const SITE_ROOT = new URL('../../../../../../', import.meta.url).href;

export const URLS = {
  wasm: new URL('build/web/shale.wasm', SITE_ROOT).href,
  wasmMt: new URL('build/web/shale_mt.wasm', SITE_ROOT).href,
  bpeWasm: new URL('build/web/shale_bpe.wasm', SITE_ROOT).href,
  kernels: new URL('kernels/webgpu_infer.wgsl', SITE_ROOT).href,
  models: new URL('models/', SITE_ROOT).href,
  refs: new URL('build/web/refs/', SITE_ROOT).href,
  fixtures: new URL('build/web/fixtures/', SITE_ROOT).href,
  tokFixtures: new URL('build/web/tokenizer_fixtures/', SITE_ROOT).href,
  tokRefs: new URL('build/web/tokenizer_refs/', SITE_ROOT).href,
};

export interface Assets {
  wasm: ArrayBuffer;
  wasmMt: ArrayBuffer | null;
  bpeWasm: ArrayBuffer;
  kernels: string;
}

export async function loadAssets(): Promise<Assets> {
  const [wasm, wasmMt, bpeWasm, kernels] = await Promise.all([
    fetch(URLS.wasm).then((r) => r.arrayBuffer()),
    fetch(URLS.wasmMt).then((r) => (r.ok ? r.arrayBuffer() : null)).catch(() => null),
    fetch(URLS.bpeWasm).then((r) => r.arrayBuffer()),
    fetch(URLS.kernels).then((r) => r.text()),
  ]);
  return { wasm, wasmMt, bpeWasm, kernels };
}

export interface BrowserEngineFactoryOpts {
  threads?: number | 'auto';
  kvFp16?: boolean | 'auto';
  maxBindingBytes?: number;
}

export function browserEngineFactory(
  a: Assets,
  device: GPUDevice | null,
  threadsOrOpts?: number | 'auto' | BrowserEngineFactoryOpts,
): EngineFactory {
  const opts: BrowserEngineFactoryOpts = typeof threadsOrOpts === 'object' && threadsOrOpts !== null
    ? threadsOrOpts
    : { threads: threadsOrOpts };
  return (backend, sil, split, telemetry) => createEngine({
    backend, sil, wasm: a.wasm, wasmMt: a.wasmMt,
    threads: opts.threads,
    kvFp16: opts.kvFp16,
    maxBindingBytes: opts.maxBindingBytes,
    kernels: a.kernels, device, split, telemetry,
  });
}

export { requestDevice };
