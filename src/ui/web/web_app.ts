import { createEngine } from '../../backends/web_registry.js';
import { generate } from '../../runtime/web_generate.js';
import { Telemetry } from '../../runtime/web_telemetry.js';
import { describeWebGpu } from '../../backends/webgpu/webgpu_device.js';
import type { Engine, Backend } from '../../backends/web_backend.js';
import { loadAssets, URLS, type Assets } from './web_host.js';
import { WebTokenizer } from '../../backends/wasm/wasm_tokenizer.js';
import { runBench } from '../../bench/web_bench.js';
import { QUANT_NAMES, parseSil, type SilModel } from '../../core/web_silicon_format.js';
import type { LogLevel, LogEntry } from '../../runtime/web_telemetry.js';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;
const tel = new Telemetry({ level: 'debug' });
let silBuf: ArrayBuffer | null = null, model: SilModel | null = null, eng: Engine | null = null, tok: WebTokenizer | null = null;
let abort: AbortController | null = null, assets: Assets | null = null;

// ---- log panel
const logEl = $('log');
const rank: Record<LogLevel, number> = { debug: 0, info: 1, warn: 2, error: 3 };
function addLog(e: LogEntry): void {
  if (rank[e.level] < rank[$<HTMLSelectElement>('lvl').value as LogLevel]) return;
  const d = document.createElement('div'); d.className = e.level;
  d.textContent = `${(e.t / 1000).toFixed(3)}s ${e.level.toUpperCase().padEnd(5)} ${e.msg}${e.data ? ' ' + JSON.stringify(e.data) : ''}`;
  const stick = logEl.scrollTop + logEl.clientHeight >= logEl.scrollHeight - 8;
  logEl.appendChild(d); if (logEl.childElementCount > 1500) logEl.firstChild?.remove();
  if (stick) logEl.scrollTop = logEl.scrollHeight;
}
tel.on((ev) => { if (ev.type === 'log') addLog(ev.entry); });
$('lvl').onchange = () => { logEl.textContent = ''; tel.entries.forEach(addLog); };
$('clr').onclick = () => { tel.entries.length = 0; logEl.textContent = ''; };
$('dl').onclick = () => {
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([tel.dump()], { type: 'text/plain' }));
  a.download = 'shale-web.log'; a.click();
};
$('sysinfo').onclick = async () => { tel.info('WebGPU adapter', await describeWebGpu()); };
window.addEventListener('error', (e) => tel.error('window error: ' + e.message));
window.addEventListener('unhandledrejection', (e) => tel.error('unhandled rejection: ' + ((e.reason as Error)?.message ?? String(e.reason))));

// ---- environment
const hasGpu = !!navigator.gpu;
$('env').textContent = `WebGPU: ${hasGpu ? 'yes' : 'no'}`;
if (!hasGpu) {
  $<HTMLSelectElement>('backend').value = 'wasm';
  for (const o of $<HTMLSelectElement>('backend').options) if (o.value !== 'wasm') o.disabled = true;
  tel.warn('WebGPU unavailable; only the wasm backend can be used');
}
void describeWebGpu().then((i) => { if (i) tel.info(`GPU: ${[i.vendor, i.architecture, i.description].filter(Boolean).join(' ')}`); });

// ---- model + layer map
const fmt = (n: number): string => (n > 1 << 20 ? (n / (1 << 20)).toFixed(2) + ' MiB' : (n / 1024).toFixed(1) + ' KiB');
function drawLayers(): void {
  if (!model) return;
  const n = model.cfg.nLayers, b = $<HTMLSelectElement>('backend').value;
  const auto = $<HTMLInputElement>('autosplit').checked;
  $<HTMLInputElement>('split').disabled = auto;
  const liveSplit = eng?.schedulerStats?.()?.split;
  const split = auto ? (liveSplit ?? Math.floor(n / 2)) : +$<HTMLInputElement>('split').value;
  $('splitWrap').style.display = b === 'hybrid' ? '' : 'none';
  $('splitv').textContent = auto ? (liveSplit !== undefined ? `auto (${split}/${n})` : 'auto') : `${split}/${n}`;
  $('layers').textContent = '';
  for (let l = 0; l < n; l++) {
    const gpu = b === 'webgpu' || (b === 'hybrid' && l < split);
    const d = document.createElement('div'); d.textContent = String(l);
    d.style.background = gpu ? 'var(--gpu)' : 'var(--cpu)'; $('layers').appendChild(d);
  }
}
const yieldFrame = (): Promise<void> => new Promise((r) => setTimeout(r, 0));
const setStatus = (s: string): void => { $('status').textContent = s; };

$('backend').onchange = () => { drawLayers(); if (silBuf) $('load').click(); };
$('split').oninput = drawLayers;
$('split').onchange = () => { if (silBuf && $<HTMLSelectElement>('backend').value === 'hybrid') $('load').click(); };
$('autosplit').onchange = () => { drawLayers(); if (silBuf && $<HTMLSelectElement>('backend').value === 'hybrid') $('load').click(); };
async function selectModel(buf: ArrayBuffer, name: string): Promise<boolean> {
  silBuf = buf;
  await yieldFrame();
  try { model = parseSil(silBuf); } catch (err) { tel.error('bad .sil: ' + (err as Error).message); return false; }
  const c = model.cfg;
  $<HTMLInputElement>('split').max = String(Math.max(1, c.nLayers - 1));
  $<HTMLInputElement>('split').value = String(Math.max(1, Math.floor(c.nLayers / 2)));
  $('modelinfo').innerHTML = Object.entries({
    file: name, size: fmt(silBuf.byteLength), layers: c.nLayers, d_model: c.dModel,
    heads: `${c.nHeads} q / ${c.nKvHeads} kv × ${c.headDim}`, d_ff: c.dFf, vocab: c.vocab, 'max seq': c.maxSeq,
    quant: QUANT_NAMES[c.quant], flags: '0x' + c.flags.toString(16),
  }).map(([k, v]) => `<div>${k}</div><div>${v}</div>`).join('');
  tel.info(`selected ${name} (${fmt(silBuf.byteLength)})`);
  drawLayers(); $<HTMLButtonElement>('load').disabled = false;
  return true;
}
$<HTMLInputElement>('file').onchange = async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0]; if (!f) return;
  await selectModel(await f.arrayBuffer(), f.name);
};

// ---- model catalog (like the Xbox UI's GET /models): models/manifest.json is written by scripts/fetch_models.sh
const DEFAULT_MODEL = 'shale_13m_15k_best_t158';
const KNOWN_MODELS = ['shale_2m_8k_muon_best_t158', 'shale_13m_15k_best_t158', 'shale_13m_organic_v3_8k_qat_t158',
  'shale_13m_organic_v3_8k_sft_t158', 'shale_25m_organic_v3_t158', 'shale_25m_organic_v3_sft_t158'];
async function loadCatalog(): Promise<string[]> {
  try {
    const r = await fetch(URLS.models + 'manifest.json');
    if (r.ok) return ((await r.json()) as { models: { name: string }[] }).models.map((m) => m.name);
  } catch { /* fall through */ }
  tel.warn('models/manifest.json missing (run scripts/fetch_models.sh); using the known release list');
  return KNOWN_MODELS;
}
async function loadTokenizerFor(name: string): Promise<void> {
  assets ??= await loadAssets();
  const candidates = [
    `${URLS.models}${name}.silbpe`,
    name.includes('8k') || name.includes('v3') ? `${URLS.models}tokenizer_organic_v3_8k.silbpe` : `${URLS.models}tokenizer.silbpe`,
  ];
  for (const url of candidates) {
    try {
      const r = await fetch(url);
      if (r.ok) { tok = await WebTokenizer.create(assets.bpeWasm, await r.arrayBuffer(), tel); return; }
    } catch { /* try next */ }
  }
  tok = null;
  tel.warn('no matching .silbpe found; falling back to raw-byte mode');
}
async function fetchModel(name: string): Promise<boolean> {
  const sel = $<HTMLSelectElement>('modelsel');
  sel.disabled = true;
  try {
    const r = await fetch(`${URLS.models}${name}.sil`);
    if (!r.ok) { tel.error(`cannot fetch ${name}.sil (HTTP ${r.status}); run scripts/fetch_models.sh and serve the repo root`); return false; }
    const ok = await selectModel(await r.arrayBuffer(), name + '.sil');
    if (ok) await loadTokenizerFor(name);
    return ok;
  } finally { sel.disabled = false; }
}
$('modelsel').onchange = async () => { if (await fetchModel($<HTMLSelectElement>('modelsel').value)) $('load').click(); };
async function initDefaultModel(): Promise<void> {
  const names = await loadCatalog();
  const sel = $<HTMLSelectElement>('modelsel');
  sel.innerHTML = names.map((n) => `<option>${n}</option>`).join('');
  const def = names.includes(DEFAULT_MODEL) ? DEFAULT_MODEL : names[0];
  if (!def) return;
  sel.value = def;
  if (await fetchModel(def)) $('load').click(); // auto-load like the Xbox UI's default model
}
$('load').onclick = async () => {
  if (!silBuf) return;
  setStatus('Loading…');
  $<HTMLButtonElement>('load').disabled = $<HTMLButtonElement>('go').disabled = $<HTMLButtonElement>('benchbtn').disabled = true; tel.reset();
  await yieldFrame();
  try {
    assets ??= await loadAssets();
    await yieldFrame();
    eng = await createEngine({ backend: $<HTMLSelectElement>('backend').value as Backend, sil: silBuf, wasm: assets.wasm, kernels: assets.kernels,
      split: $<HTMLInputElement>('autosplit').checked ? 'auto' : +$<HTMLInputElement>('split').value, telemetry: tel });
    $<HTMLButtonElement>('go').disabled = $<HTMLButtonElement>('benchbtn').disabled = false;
    setStatus('Ready');
  } catch (err) { tel.error('load failed: ' + ((err as Error).stack ?? String(err))); eng = null; setStatus('Error'); }
  $<HTMLButtonElement>('load').disabled = false;
  drawLayers();
};

// ---- generate
const decode = (ids: number[]): string => String.fromCharCode(...ids.map((t) => (t >= 1 && t <= 256 ? t - 1 : 63)));
$('go').onclick = async () => {
  if (!eng) return;
  const c = eng.cfg, text = $<HTMLTextAreaElement>('prompt').value;
  const prompt = tok && tok.vocab === c.vocab ? tok.encode(text) : [...new TextEncoder().encode(text)].map((b) => b + 1);
  if (!prompt.length) { tel.error('prompt is empty'); return; }
  const bad = prompt.find((t) => !(t >= 0 && t < c.vocab));
  if (bad !== undefined) { tel.error(`token id ${bad} outside vocab (0..${c.vocab - 1})`); return; }
  abort = new AbortController();
  setStatus('Generating…');
  $<HTMLButtonElement>('go').disabled = true; $<HTMLButtonElement>('stop').disabled = false; tel.reset();
  const gen: number[] = []; $('out').textContent = '';
  const stream = tok ? tok.stream() : null;
  let outText = '';
  const t0 = performance.now();
  try {
    for await (const s of generate(eng, prompt, { maxNew: +$<HTMLInputElement>('maxnew').value, temperature: +$<HTMLInputElement>('temp').value, signal: abort.signal })) {
      if (tok && tok.isStop(s.token)) break;
      gen.push(s.token);
      if (stream) { outText += stream.push(s.token); $('out').textContent = text + outText; }
      else $('out').textContent = text + '▸' + decode(gen);
      refresh();
    }
    if (stream) { outText += stream.flush(); $('out').textContent = text + outText; }
  } catch (err) { tel.error('generation failed: ' + ((err as Error).stack ?? String(err))); }
  tel.info(`generated ${gen.length} tokens in ${((performance.now() - t0) / 1000).toFixed(2)} s`);
  $<HTMLButtonElement>('go').disabled = false; $<HTMLButtonElement>('stop').disabled = true;
  setStatus('Ready');
};
$('stop').onclick = () => abort?.abort();

$('benchbtn').onclick = async () => {
  if (!silBuf) return;
  setStatus('Benchmarking…');
  $<HTMLButtonElement>('benchbtn').disabled = $<HTMLButtonElement>('go').disabled = true;
  $('benchout').textContent = 'Running benchmark…';
  try {
    assets ??= await loadAssets();
    const backends: Backend[] = hasGpu ? ['wasm', 'webgpu', 'hybrid'] : ['wasm'];
    const rep = await runBench({
      models: [{ name: $<HTMLSelectElement>('modelsel').value || 'model', sil: silBuf }],
      backends,
      hybridSplits: 'auto',
      promptTokens: 16, decodeTokens: 32, warmupTokens: 4, repeats: 1, profileTokens: 0,
      createEngine: (backend, sil, split, t) => createEngine({ backend, sil, wasm: assets!.wasm, kernels: assets!.kernels, split, telemetry: t }),
      log: (l) => tel.info(l),
    });
    const mx = Math.max(1, ...rep.records.map((r) => r.decodeTokPerSec ?? 0));
    $('benchout').innerHTML =
      `<div class="bar" style="color:var(--dim);font-size:11px"><div class="n">Backend</div><div class="t" style="background:none">Decode</div><div class="v" style="width:180px">tok/s · prefill · GB/s</div></div>` +
      rep.records.map((r) => {
        if (r.error) return `<div class="bar"><div class="n">${r.backend}</div><div style="color:var(--bad)">${r.error}</div></div>`;
        const tps = r.decodeTokPerSec ?? 0;
        const pre = r.prefillTokPerSec ?? 0;
        const gbs = r.effectiveGBs ?? 0;
        const color = r.backend === 'webgpu' ? 'var(--gpu)' : r.backend === 'wasm' ? 'var(--cpu)' : 'var(--ok)';
        return `<div class="bar"><div class="n">${r.backend}${r.split === 'auto' ? ' (auto)' : ''}</div><div class="t"><i style="width:${(100 * tps / mx).toFixed(1)}%;background:${color}"></i></div><div class="v" style="width:180px">${tps.toFixed(1)} · ${pre.toFixed(0)} · ${gbs.toFixed(2)}</div></div>`;
      }).join('');
  } catch (err) {
    $('benchout').textContent = 'Benchmark failed: ' + ((err as Error).message ?? String(err));
  }
  $<HTMLButtonElement>('benchbtn').disabled = $<HTMLButtonElement>('go').disabled = false;
  setStatus('Ready');
};

// ---- stats rendering
function spark(): void {
  const cv = $<HTMLCanvasElement>('spark'), g = cv.getContext('2d')!, ms = tel.tokenMs;
  g.clearRect(0, 0, cv.width, cv.height); if (ms.length < 2) return;
  const mx = Math.max(...ms) * 1.1; g.strokeStyle = '#4fc3f7'; g.beginPath();
  ms.forEach((v, i) => { const x = i / (ms.length - 1) * cv.width, y = cv.height - v / mx * cv.height; if (i) g.lineTo(x, y); else g.moveTo(x, y); });
  g.stroke(); g.fillStyle = '#8b93a5'; g.fillText(`${mx.toFixed(1)} ms`, 4, 11); g.fillText('per-token latency', cv.width - 110, 11);
}
function refresh(): void {
  const s = tel.snapshot();
  $('big').innerHTML = `${s.tokPerSec.toFixed(1)} <small>tok/s (last 32)</small>`;
  const b = $<HTMLSelectElement>('backend').value;
  const wallMs = s.phases['forward']?.total ?? 0;
  const gpuMs = s.phases['hybrid.gpu']?.total ?? (b === 'webgpu' ? wallMs : 0);
  const cpuMs = (s.phases['hybrid.cpu_layers']?.total ?? 0) + (s.phases['hybrid.cpu_head']?.total ?? 0) + (b === 'wasm' ? wallMs : 0);
  const gpuActive = wallMs > 0 ? Math.min(100, 100 * gpuMs / wallMs) : 0;
  const cpuActive = wallMs > 0 ? Math.min(100, 100 * cpuMs / wallMs) : 0;
  $('util').innerHTML =
    `<div class="bar"><div class="n">GPU active</div><div class="t"><i style="width:${gpuActive.toFixed(1)}%;background:var(--gpu)"></i></div><div class="v">${gpuActive.toFixed(0)}%</div></div>` +
    `<div class="bar"><div class="n">CPU active</div><div class="t"><i style="width:${cpuActive.toFixed(1)}%;background:var(--cpu)"></i></div><div class="v">${cpuActive.toFixed(0)}%</div></div>`;
  if (b === 'hybrid' && $<HTMLInputElement>('autosplit').checked) drawLayers();
  const rows = Object.entries(s.phases).filter(([n]) => n !== 'forward' && n !== 'prefill');
  if (rows.length) {
    const mx = Math.max(1e-6, ...rows.map(([, p]) => p.total / p.count));
    $('phases').innerHTML = rows.map(([n, p]) => {
      const m = p.total / p.count;
      const label = n.replace(/^hybrid\./, '');
      return `<div class="bar"><div class="n">${label}</div><div class="t"><i style="width:${(m / mx * 100).toFixed(0)}%;${n.includes('cpu') || n.includes('wasm') ? 'background:var(--cpu)' : ''}"></i></div><div class="v">${m.toFixed(2)} ms</div></div>`;
    }).join('');
  }
  const gs = s.gauges, num = (k: string): number | undefined => (typeof gs[k] === 'number' ? (gs[k] as number) : undefined);
  const rowsG: [string, string | undefined][] = [
    ['model', num('model.bytes') !== undefined ? fmt(num('model.bytes')!) : undefined],
    ['GPU buffers', num('gpu.buffer_bytes') !== undefined ? fmt(num('gpu.buffer_bytes')!) : undefined],
    ['wasm memory', num('wasm.memory_bytes') !== undefined ? fmt(num('wasm.memory_bytes')!) : undefined],
    ['FFN sparsity', num('ffn.sparsity_pct') !== undefined ? num('ffn.sparsity_pct')!.toFixed(1) + '%' : undefined],
    ['tokens', tel.phases.get('forward')?.count?.toString()],
  ];
  $('gauges').innerHTML = rowsG.filter(([, v]) => v !== undefined).map(([k, v]) => `<div>${k}</div><div>${v}</div>`).join('');
  spark();
}
if (typeof ResizeObserver !== 'undefined') new ResizeObserver(spark).observe($('spark'));
setInterval(refresh, 500);
tel.info('ready');
void initDefaultModel();
