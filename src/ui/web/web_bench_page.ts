import {
  runBench, resolveSuiteModels, CANONICAL_MODEL_SUITE,
  type ModelInput, type Ref, type BenchReport, type SuitePreset,
} from '../../bench/web_bench.js';
import { renderReport } from '../../bench/web_report.js';
import type { Backend } from '../../backends/web_backend.js';
import { describeWebGpuEnv } from '../../backends/webgpu/webgpu_device.js';
import { probeWebNnDevices } from '../../backends/webnn/webnn_device.js';
import { browserEngineFactory, loadAssets, requestDevice, URLS } from './web_host.js';

declare global { interface Window { __BENCH_RESULT__?: BenchReport; __BENCH_DONE__?: boolean; __BENCH_ERROR__?: string } }

const q = new URLSearchParams(location.search);
const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;
const lines: string[] = [];
const log = (l: string): void => { lines.push(l); $('log').textContent = lines.join('\n'); };

const defaults = {
  models: q.get('models') ?? 'shale_13m_15k_best_t158',
  backends: q.get('backends') ?? 'auto',
  prompt: q.get('prompt') ?? '32',
  decode: q.get('decode') ?? '64',
  repeats: q.get('repeats') ?? '3',
  splits: q.get('splits') ?? 'auto',
  label: q.get('label') ?? 'browser',
};
for (const [k, v] of Object.entries(defaults)) $<HTMLInputElement>(k).value = v;
$<HTMLInputElement>('adaptive').checked = q.get('adaptive') === '1' || ['suite', 'canonical', 'all'].includes(defaults.models);

async function resolveModelList(raw: string): Promise<string[]> {
  const tok = raw.trim();
  if (tok === 'suite' || tok === 'canonical' || tok === 'shale' || tok === 'all') {
    const preset: SuitePreset = tok === 'suite' ? 'canonical' : tok;
    try {
      const r = await fetch(`${URLS.models}manifest.json`, { cache: 'no-store' });
      if (r.ok) {
        const d = (await r.json()) as { models?: { name: string; bytes?: number }[] };
        if (d.models?.length) return resolveSuiteModels(preset, d.models);
      }
    } catch { /* fall back */ }
    return [...CANONICAL_MODEL_SUITE];
  }
  return tok.split(',').map((s) => s.trim().replace(/\.sil$/, '')).filter(Boolean);
}

async function run(): Promise<void> {
  window.__BENCH_DONE__ = false;
  window.__BENCH_ERROR__ = undefined;
  $('go').setAttribute('disabled', '');
  const val = (id: string): string => $<HTMLInputElement>(id).value;
  try {
    const assets = await loadAssets();
    const rawBk = val('backends').trim();
    const wn = await probeWebNnDevices();
    let device: GPUDevice | null = null;
    let backends: Backend[];
    if (!rawBk || rawBk === 'auto') {
      try { device = await requestDevice(); } catch { device = null; }
      backends = ['wasm'];
      if (device) backends.push('webgpu', 'hybrid');
      if (wn.cpu) backends.push('webnn-cpu');
      if (wn.gpu) backends.push('webnn-gpu');
      if (wn.npu) backends.push('webnn-npu');
    } else {
      backends = rawBk.split(',').map((s) => s.trim()).filter(Boolean) as Backend[];
      if (backends.some((b) => b === 'webgpu' || b === 'hybrid')) {
        device = await requestDevice();
      }
    }
    log(`active backends (${backends.length}): ${backends.join(', ')}`);
    const names = await resolveModelList(val('models'));
    log(`suite models (${names.length}): ${names.join(', ')}`);

    const models: ModelInput[] = names.map((name, idx) => ({
      name,
      load: async () => {
        log(`[${idx + 1}/${names.length}] fetching ${name}.sil`);
        const resp = await fetch(`${URLS.models}${name}.sil`);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${name}.sil`);
        const sil = await resp.arrayBuffer();
        const r = await fetch(`${URLS.refs}${name}.ref.json`);
        const ref = r.ok ? ((await r.json()) as Ref) : undefined;
        log(`  ${(sil.byteLength / 1048576).toFixed(1)} MiB, reference ${r.ok ? 'found (native scalar)' : 'auto (WASM C99)'}`);
        return { sil, ref };
      },
    }));

    const sp = val('splits');
    const rep = await runBench({
      models,
      backends,
      createEngine: browserEngineFactory(assets, device),
      env: {
        ...(await describeWebGpuEnv(device)),
        webnn: { available: wn.available, cpu: Boolean(wn.cpu), gpu: Boolean(wn.gpu), npu: Boolean(wn.npu) },
      },
      hybridSplits: sp === 'auto' || sp === 'sweep' ? sp : sp.split(',').map((x) => (x === 'auto' ? 'auto' : Number(x))),
      promptTokens: +val('prompt'),
      decodeTokens: +val('decode'),
      repeats: +val('repeats'),
      adaptiveTokens: $<HTMLInputElement>('adaptive').checked,
      verifyAgainstWasm: true,
      log,
    });
    rep.label = val('label');
    window.__BENCH_RESULT__ = rep;
    $('md').textContent = renderReport(rep).md;
    $('json').textContent = JSON.stringify(rep);
    document.title = 'BENCH-DONE';
  } catch (e) {
    window.__BENCH_ERROR__ = e instanceof Error ? (e.stack ?? e.message) : String(e);
    log('ERROR ' + window.__BENCH_ERROR__);
    document.title = 'BENCH-ERROR';
  }
  window.__BENCH_DONE__ = true;
  $('go').removeAttribute('disabled');
}

$('go').onclick = () => { void run(); };
$('pSuite').onclick = () => {
  $<HTMLInputElement>('models').value = 'suite';
  $<HTMLInputElement>('repeats').value = '1';
  $<HTMLInputElement>('adaptive').checked = true;
  $<HTMLInputElement>('label').value = 'suite';
  void run();
};
$('pAll').onclick = () => {
  $<HTMLInputElement>('models').value = 'all';
  $<HTMLInputElement>('repeats').value = '1';
  $<HTMLInputElement>('adaptive').checked = true;
  $<HTMLInputElement>('label').value = 'suite-all';
  void run();
};
$('dl').onclick = () => {
  if (!window.__BENCH_RESULT__) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(window.__BENCH_RESULT__, null, 1)], { type: 'application/json' }));
  a.download = `shale-web-bench-${window.__BENCH_RESULT__.label}.json`;
  a.click();
};
if (q.get('auto') === '1') void run();
