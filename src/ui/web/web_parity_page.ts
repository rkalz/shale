import { canUseSharedWasmMemory } from '../../backends/wasm/wasm_pool.js';
import { runParity } from '../../bench/web_parity.js';
import type { Backend } from '../../backends/web_backend.js';
import { createEngine } from '../../backends/web_registry.js';
import { WebTokenizer } from '../../backends/wasm/wasm_tokenizer.js';
import { probeWebNnDevices } from '../../backends/webnn/webnn_device.js';
import { browserEngineFactory, loadAssets, requestDevice, URLS } from './web_host.js';

const o = document.getElementById('o') as HTMLPreElement;
const lines: string[] = [];
const log = (l: string): void => { lines.push(l); o.textContent = lines.join('\n'); };

async function runInBrowserTokenizerParity(bpeWasm: ArrayBuffer): Promise<number> {
  const cases = ['synth_bpe1', 'synth_gpt2', 'synth_spm'];
  let bad = 0;
  for (const name of cases) {
    const [bpeRes, refRes] = await Promise.all([
      fetch(`${URLS.tokFixtures}${name}.silbpe`),
      fetch(`${URLS.tokRefs}${name}.json`),
    ]);
    if (!bpeRes.ok || !refRes.ok) continue;
    const bpeBuf = await bpeRes.arrayBuffer();
    const ref = (await refRes.json()) as { cases: { text: string; ids: number[] }[] };
    const tok = await WebTokenizer.create(bpeWasm, bpeBuf);
    let okCount = 0;
    for (const c of ref.cases) {
      const got = tok.encode(c.text, false);
      if (got.length === c.ids.length && got.every((v, idx) => v === c.ids[idx])) okCount++;
    }
    const pass = okCount === ref.cases.length;
    if (!pass) bad++;
    log(`${pass ? 'PASS' : 'FAIL'} tok/${name}  encodings=${okCount}/${ref.cases.length}`);
  }
  return bad;
}

try {
  const q = new URLSearchParams(location.search);
  const assets = await loadAssets();
  const dir = q.get('dir') ?? URLS.fixtures;
  const load = (async (f: string, k: string) => {
    const r = await fetch(dir + f);
    if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${dir + f}`);
    return k === 'json' ? r.json() : r.arrayBuffer();
  }) as Parameters<typeof runParity>[0]['load'];

  let device: GPUDevice | null = null;
  try { device = await requestDevice(); } catch { device = null; }
  const wn = await probeWebNnDevices();

  const reqBackends = q.get('backends');
  let backends: Backend[];
  if (reqBackends && reqBackends !== 'auto') {
    backends = reqBackends.split(',').filter(Boolean) as Backend[];
  } else {
    backends = ['wasm'];
    if (device) backends.push('webgpu', 'hybrid');
    if (wn.cpu) backends.push('webnn-cpu');
    if (wn.gpu) backends.push('webnn-gpu');
    if (wn.npu) backends.push('webnn-npu');
  }

  log(`CAPS backends=[${backends.join(',')}] webgpu=${device ? 'yes' : 'no'} webnn=[${(['cpu', 'gpu', 'npu'] as const).filter((d) => wn[d]).join(',')}] ua=${navigator.userAgent}`);

  let reqFail = 0;
  if (q.get('require_gpu') === '1' && !device) {
    log('FAIL require_gpu: expected WebGPU device, got null');
    reqFail++;
  }
  if (q.get('require_webnn') === '1' && !wn.npu) {
    log('FAIL require_webnn: expected WebNN NPU context, got null');
    reqFail++;
  }

  const res = await runParity({
    load,
    createEngine: browserEngineFactory(assets, device),
    createWave6Engine: (backend, sil, opts) => createEngine({
      backend, sil, wasm: assets.wasm, wasmMt: assets.wasmMt, kernels: assets.kernels, device,
      split: opts.split, kvFp16: opts.kvFp16, maxBindingBytes: opts.maxBindingBytes, telemetry: opts.telemetry,
    }),
    backends,
    tol: 2e-3,
    log,
  });
  if (backends.includes('wasm') && assets.wasmMt && canUseSharedWasmMemory()) {
    const resMt = await runParity({
      load,
      createEngine: browserEngineFactory(assets, device, 4),
      backends: ['wasm'],
      tol: 2e-3,
      log: (l) => log(l.replace('/wasm', '/wasm-4T-SAB')),
    });
    res.push(...resMt);
  }
  const tokBad = q.get('tok') === '0' ? 0 : await runInBrowserTokenizerParity(assets.bpeWasm);
  const bad = res.filter((r) => !r.pass).length + tokBad + reqFail;
  log(`RESULT ${res.length - res.filter((r) => !r.pass).length}/${res.length} engine checks passed${tokBad ? ` (${tokBad} tokenizer failures)` : ''}`);
  document.title = bad ? 'PARITY-FAIL' : 'PARITY-OK';
} catch (e) {
  log('ERROR ' + (e instanceof Error ? (e.stack ?? e.message) : String(e)));
  document.title = 'PARITY-ERROR';
}
