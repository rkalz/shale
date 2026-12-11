import { runParity } from './parity_core.js';
import { requestDevice } from './shale.js';

const o = document.getElementById('o') as HTMLPreElement;
const lines: string[] = [];
const log = (l: string): void => { lines.push(l); o.textContent = lines.join('\n'); };
try {
  const wasm = await (await fetch('./shale.wasm')).arrayBuffer();
  const dir = new URLSearchParams(location.search).get('dir') ?? '/build/web/fixtures/';
  const load = (async (f: string, k: string) => { const r = await fetch(dir + f); return k === 'json' ? r.json() : r.arrayBuffer(); }) as Parameters<typeof runParity>[0]['load'];
  const device = await requestDevice();
  const res = await runParity({ load, wasm, device, backends: ['wasm', 'webgpu', 'hybrid'], tol: 2e-3, log });
  const bad = res.filter((r) => !r.pass).length;
  log(`RESULT ${res.length - bad}/${res.length} passed`);
  document.title = bad ? 'PARITY-FAIL' : 'PARITY-OK';
} catch (e) { log('ERROR ' + (e instanceof Error ? e.stack : String(e))); document.title = 'PARITY-ERROR'; }
