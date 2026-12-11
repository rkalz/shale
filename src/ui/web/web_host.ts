// Browser host glue shared by the UI pages: asset URLs (repo root is served) and engine construction.
import { createEngine } from '../../backends/web_registry.js';
import { requestDevice } from '../../backends/webgpu/webgpu_device.js';
import type { EngineFactory } from '../../backends/web_backend.js';

export const URLS = {
  wasm: '/build/web/shale.wasm',
  bpeWasm: '/build/web/shale_bpe.wasm',
  kernels: '/kernels/webgpu_infer.wgsl',
  models: '/models/',
  refs: '/build/web/refs/',
  fixtures: '/build/web/fixtures/',
};

export interface Assets { wasm: ArrayBuffer; bpeWasm: ArrayBuffer; kernels: string }

export async function loadAssets(): Promise<Assets> {
  const [wasm, bpeWasm, kernels] = await Promise.all([
    fetch(URLS.wasm).then((r) => r.arrayBuffer()),
    fetch(URLS.bpeWasm).then((r) => r.arrayBuffer()),
    fetch(URLS.kernels).then((r) => r.text()),
  ]);
  return { wasm, bpeWasm, kernels };
}

export function browserEngineFactory(a: Assets, device: GPUDevice | null): EngineFactory {
  return (backend, sil, split, telemetry) => createEngine({ backend, sil, wasm: a.wasm, kernels: a.kernels, device, split, telemetry });
}

export { requestDevice };
