import { runBench, type ModelInput, type Ref, type BenchReport } from '../../bench/web_bench.js';
import { renderReport } from '../../bench/web_report.js';
import type { Backend } from '../../backends/web_backend.js';
import { describeWebGpuEnv } from '../../backends/webgpu/webgpu_device.js';
import { browserEngineFactory, loadAssets, requestDevice, URLS } from './web_host.js';

declare global { interface Window { __BENCH_RESULT__?: BenchReport; __BENCH_DONE__?: boolean; __BENCH_ERROR__?: string } }

const q = new URLSearchParams(location.search);
const $ = (id: string): HTMLElement => document.getElementById(id)!;
const lines: string[] = [];
const log = (l: string): void => { lines.push(l); $('log').textContent = lines.join('\n'); };

const defaults = { models: q.get('models') ?? 'shale_13m_15k_best_t158', backends: q.get('backends') ?? 'wasm,webgpu,hybrid',
  prompt: q.get('prompt') ?? '32', decode: q.get('decode') ?? '64', repeats: q.get('repeats') ?? '3', splits: q.get('splits') ?? 'auto', label: q.get('label') ?? 'browser' };
for (const [k, v] of Object.entries(defaults)) ($(k) as HTMLInputElement).value = v;

async function run(): Promise<void> {
  $('go').setAttribute('disabled', '');
  const val = (id: string): string => ($(id) as HTMLInputElement).value;
  try {
    const assets = await loadAssets();
    const backends = val('backends').split(',').filter(Boolean) as Backend[];
    const device = backends.some((b) => b !== 'wasm') ? await requestDevice() : null;
    const models: ModelInput[] = [];
    for (const name of val('models').split(',').filter(Boolean)) {
      log(`fetching ${name}.sil`);
      const sil = await (await fetch(`${URLS.models}${name}.sil`)).arrayBuffer();
      const r = await fetch(`${URLS.refs}${name}.ref.json`);
      models.push({ name, sil, ref: r.ok ? ((await r.json()) as Ref) : undefined });
      log(`  ${(sil.byteLength / 1048576).toFixed(1)} MiB, reference ${r.ok ? 'found' : 'missing (no verify)'}`);
    }
    const sp = val('splits');
    const rep = await runBench({
      models, backends, createEngine: browserEngineFactory(assets, device), env: await describeWebGpuEnv(device),
      hybridSplits: sp === 'auto' || sp === 'sweep' ? sp : sp.split(',').map(Number),
      promptTokens: +val('prompt'), decodeTokens: +val('decode'), repeats: +val('repeats'), log,
    });
    rep.label = val('label');
    window.__BENCH_RESULT__ = rep;
    $('md').textContent = renderReport(rep).md;
    $('json').textContent = JSON.stringify(rep);
    document.title = 'BENCH-DONE';
  } catch (e) {
    window.__BENCH_ERROR__ = e instanceof Error ? (e.stack ?? e.message) : String(e);
    log('ERROR ' + window.__BENCH_ERROR__); document.title = 'BENCH-ERROR';
  }
  window.__BENCH_DONE__ = true;
  $('go').removeAttribute('disabled');
}
$('go').onclick = () => { void run(); };
$('dl').onclick = () => {
  if (!window.__BENCH_RESULT__) return;
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(window.__BENCH_RESULT__, null, 1)], { type: 'application/json' }));
  a.download = `shale-web-bench-${window.__BENCH_RESULT__.label}.json`; a.click();
};
if (q.get('auto') === '1') void run();
