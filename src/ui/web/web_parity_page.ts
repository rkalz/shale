import { runParity } from '../../bench/web_parity.js';
import { browserEngineFactory, loadAssets, requestDevice, URLS } from './web_host.js';

const o = document.getElementById('o') as HTMLPreElement;
const lines: string[] = [];
const log = (l: string): void => { lines.push(l); o.textContent = lines.join('\n'); };
try {
  const assets = await loadAssets();
  const dir = new URLSearchParams(location.search).get('dir') ?? URLS.fixtures;
  const load = (async (f: string, k: string) => { const r = await fetch(dir + f); return k === 'json' ? r.json() : r.arrayBuffer(); }) as Parameters<typeof runParity>[0]['load'];
  const device = await requestDevice();
  const res = await runParity({ load, createEngine: browserEngineFactory(assets, device), backends: ['wasm', 'webgpu', 'hybrid'], tol: 2e-3, log });
  const bad = res.filter((r) => !r.pass).length;
  log(`RESULT ${res.length - bad}/${res.length} passed`);
  document.title = bad ? 'PARITY-FAIL' : 'PARITY-OK';
} catch (e) { log('ERROR ' + (e instanceof Error ? e.stack : String(e))); document.title = 'PARITY-ERROR'; }
