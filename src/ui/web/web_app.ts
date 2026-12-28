// Shale Web Control & Task Manager UI entrypoint.
import { generate } from '../../runtime/web_generate.js';
import {
  describeWebGpu, diagnoseWebGpuUnavailable,
} from '../../backends/webgpu/webgpu_device.js';
import { probeWebNnDevices } from '../../backends/webnn/webnn_device.js';
import type { Backend } from '../../backends/web_backend.js';
import {
  QUANT_NAMES, activeBytesFromConfig, isSilByteSource, probeBpeHeader, probeSilHeader, readSilConfig,
  silSourceFromUrl, type SilInput,
} from '../../core/web_silicon_format.js';
import { URLS } from './web_host.js';
import {
  $, ALL_METRICS, DEFAULT_MODEL, MAX_PINNED_SIL_BYTES, app, consolePrint, cpuThreads, esc, fmtBytes,
  hasGpuApi, pushToast, recordComputeSample, syncAvailableBackendOptions, tel, yieldFrame,
} from './web_app_state.js';
import { drawLayers, drawPerf, perfTick } from './web_app_charts.js';
import {
  fetchBufferWithIo, instantiateActiveEngine, loadCatalog, readLocalFileWithIo, renderCatalogPanel,
  setBusyState, switchModel, switchTokenizer, updateBpeMismatchBanner,
} from './web_app_catalog.js';
import {
  exportLastReportJson, exportLastReportMd, runFullModelSuite, runModelBench,
} from './web_app_bench_ui.js';
import {
  runBenchShapes, runDecodeProfile, runSelfTest, runVerifyParity,
} from './web_app_verify.js';

const logEl = $<HTMLPreElement>('logs');
const autoScrEl = $<HTMLInputElement>('autoScr');

logEl.addEventListener('scroll', () => {
  const atBot = (logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight) < 28;
  if (!atBot && autoScrEl.checked) autoScrEl.checked = false;
  else if (atBot && !autoScrEl.checked) autoScrEl.checked = true;
});

tel.on((ev) => {
  if (ev.type === 'log') {
    const pfx = ev.entry.level === 'error' ? '[ERROR] ' : ev.entry.level === 'warn' ? '[WARN] ' : '[WEB] ';
    const extra = ev.entry.data !== undefined ? ' ' + JSON.stringify(ev.entry.data) : '';
    consolePrint(`${pfx}${ev.entry.msg}${extra}`);
  }
});

window.addEventListener('error', (e) => consolePrint(`[ERROR] ${e.message}`));
window.addEventListener('unhandledrejection', (e) => consolePrint(`[ERROR] ${(e.reason as Error)?.message ?? String(e.reason)}`));

function setViewMode(m: 'split' | 'tm' | 'logs'): void {
  (['split', 'tm', 'logs'] as const).forEach((k) => $('m_' + k).classList.toggle('act', k === m));
  $('tmPanel').classList.toggle('hide', m === 'logs');
  $('rightCol').classList.toggle('hide', m === 'tm');
  $('wrap').style.gridTemplateColumns = m === 'split' ? '' : '1fr';
  requestAnimationFrame(drawPerf);
}
$('m_split').onclick = () => setViewMode('split');
$('m_tm').onclick = () => setViewMode('tm');
$('m_logs').onclick = () => setViewMode('logs');

ALL_METRICS.forEach((m) => {
  $('c_' + m).onclick = () => {
    app.selMetric = m;
    ALL_METRICS.forEach((k) => $('c_' + k).classList.toggle('sel', k === m));
    drawPerf();
  };
});
ALL_METRICS.forEach((k) => $('c_' + k).classList.toggle('sel', k === app.selMetric));

function setCtrlTab(t: 'run' | 'ben' | 'io'): void {
  (['run', 'ben', 'io'] as const).forEach((k) => {
    $('ct_' + k).classList.toggle('act', k === t);
    $('cp_' + k).classList.toggle('hide', k !== t);
  });
}
$('ct_run').onclick = () => setCtrlTab('run');
$('ct_ben').onclick = () => setCtrlTab('ben');
$('ct_io').onclick = () => setCtrlTab('io');

$('btnLogBot').onclick = () => { autoScrEl.checked = true; logEl.scrollTop = logEl.scrollHeight; };
$('btnLogClr').onclick = () => { app.logBuf = ''; logEl.textContent = ''; };
$('btnLogDl').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([app.logBuf], { type: 'text/plain' }));
  a.download = 'shale-web.log';
  a.click();
};
$('btnLogGpu').onclick = async () => {
  const info = await describeWebGpu();
  consolePrint(`[GPU] ${JSON.stringify(info)}`);
};

$('btnStop').onclick = () => {
  app.abort?.abort();
  app.statusText = 'Stopping…';
  drawPerf();
};

$('r_mod').onchange = () => { if (!app.busy) void switchModel($<HTMLSelectElement>('r_mod').value); };
$('r_bpe').onchange = () => { if (!app.busy) void switchTokenizer($<HTMLSelectElement>('r_bpe').value); };
$('r_bk').onchange = () => { app.lastProfile = null; drawLayers(); if (!app.busy && app.silName) void instantiateActiveEngine(); };
$('r_auto').onchange = () => { app.lastProfile = null; drawLayers(); if (!app.busy && app.silName && $<HTMLSelectElement>('r_bk').value === 'hybrid') void instantiateActiveEngine(); };
$('r_split').oninput = () => drawLayers();
$('r_split').onchange = () => { app.lastProfile = null; if (!app.busy && app.silName && $<HTMLSelectElement>('r_bk').value === 'hybrid') void instantiateActiveEngine(); };
$('r_pre').onchange = () => {
  const v = $<HTMLSelectElement>('r_pre').value;
  if (v) { $<HTMLInputElement>('pr').value = v; $<HTMLSelectElement>('r_pre').value = ''; }
};

function appendTranscript(s: string): void {
  app.transcript += s;
  if (app.transcript.length > 24000) app.transcript = app.transcript.slice(-18000);
  const cb = $('chatBox');
  cb.classList.remove('empty');
  cb.textContent = app.transcript;
  cb.scrollTop = cb.scrollHeight;
}

$('btnClrChat').onclick = () => {
  app.transcript = '';
  const cb = $('chatBox');
  cb.classList.add('empty');
  cb.textContent = '(Output will stream here token-by-token…)';
};

$<HTMLInputElement>('pr').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !app.busy && app.eng) { e.preventDefault(); void runInteractiveGenerate(); }
});

async function runInteractiveGenerate(): Promise<void> {
  if (!app.eng || !app.model || app.busy) return;
  if (app.tok && updateBpeMismatchBanner()) {
    pushToast('Tokenizer Vocab Mismatch', `${app.bpeName} (V=${app.tok.vocab}) != model (V=${app.model.cfg.vocab})`, 'err');
    return;
  }
  const rawPrompt = $<HTMLInputElement>('pr').value;
  if (!rawPrompt.trim()) { pushToast('Empty Prompt', 'Enter a prompt first.', 'err'); return; }
  const chatFmt = $<HTMLInputElement>('r_chat').checked && app.tok !== null;
  const formatted = chatFmt ? app.tok!.formatChat(rawPrompt, true) : rawPrompt;
  const promptIds = app.tok ? app.tok.encode(formatted, true) : [...new TextEncoder().encode(rawPrompt)].map((b) => b + 1);
  if (!promptIds.length) { consolePrint('[ERROR] Encoded prompt is empty.'); return; }
  const maxNew = Math.max(1, Math.min(512, +$<HTMLInputElement>('r_tok').value || 80));
  const temp = +$<HTMLSelectElement>('r_tmp').value || 0;
  const bk = $<HTMLSelectElement>('r_bk').value as Backend;

  app.abort = new AbortController();
  setBusyState(true, 'GENERATE', `Generating (${app.eng.name})…`);
  appendTranscript(`${app.transcript ? '\n\n' : ''}> ${rawPrompt}\n`);

  const stream = app.tok ? app.tok.stream() : null;
  let gen = 0;
  let prefillMs = 0, prefillCount = 0;
  let decodeStart = performance.now();
  let lastYield = performance.now();
  let prevSampleEnd = performance.now();

  try {
    for await (const tokEv of generate(app.eng, promptIds, {
      maxNew,
      temperature: temp,
      repPenalty: 1.15,
      signal: app.abort.signal,
      onPrefill: (ms, nTok) => {
        prefillMs = ms;
        prefillCount = nTok;
        app.lastPrefillTokS = ms > 0 ? (1000 * nTok) / ms : 0;
        recordComputeSample(bk, ms, app.modelActiveBytes * nTok, tel);
        decodeStart = performance.now();
        prevSampleEnd = decodeStart;
      },
    })) {
      const now = performance.now();
      recordComputeSample(bk, now - prevSampleEnd, app.modelActiveBytes, tel);
      prevSampleEnd = now;

      if (app.tok && app.tok.isStop(tokEv.token)) break;
      gen++;
      app.genTokensTotal++;
      const piece = stream ? stream.push(tokEv.token) : String.fromCharCode(tokEv.token >= 1 && tokEv.token <= 256 ? tokEv.token - 1 : 63);
      if (piece) appendTranscript(piece);

      const elapsedSec = Math.max(1e-6, (now - decodeStart) / 1000);
      app.curLiveTokS = gen / elapsedSec;
      app.lastDecodeTokS = app.curLiveTokS;
      app.statusText = `Generating (${app.eng.name}): ${gen} tok | ${app.curLiveTokS.toFixed(1)} tok/s`;

      if (now - lastYield >= 20) {
        drawLayers();
        drawPerf();
        await yieldFrame();
        lastYield = performance.now();
        prevSampleEnd = lastYield;
      }
    }
    if (stream) {
      const tail = stream.flush();
      if (tail) appendTranscript(tail);
    }
    const dt = Math.max(1e-6, (performance.now() - decodeStart) / 1000);
    const tps = gen > 0 ? gen / dt : 0;
    app.lastDecodeTokS = tps;
    const sp = app.eng.ffnSparsity?.() ?? 0;
    consolePrint(`[GEN] ${gen} tokens in ${dt.toFixed(3)}s (${tps.toFixed(2)} tok/s | prefill=${app.lastPrefillTokS.toFixed(1)} tok/s (${prefillCount} tok, ${prefillMs.toFixed(1)}ms) | backend=${app.eng.name} | temp=${temp.toFixed(1)} | sparsity=${sp.toFixed(1)}%)`);
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Generation failed: ${msg}`);
    pushToast('Generation Failed', msg, 'err');
  } finally {
    app.curLiveTokS = 0;
    setBusyState(false, 'IDLE', `Ready (${app.eng.name})`);
  }
}

$('btnGen').onclick = () => { void runInteractiveGenerate(); };
$('bDlSuiteMd').onclick = exportLastReportMd;
$('bDlSuiteJson').onclick = exportLastReportJson;

const openBenchTab = (): void => setCtrlTab('ben');
$('qBench').onclick = $('bRunBench').onclick = () => { void runModelBench(openBenchTab); };
$('qSuite').onclick = $('bRunSuite').onclick = () => { void runFullModelSuite(openBenchTab); };
$('qProf').onclick = $('bRunProf').onclick = $('btnInlineProf').onclick = () => { void runDecodeProfile(); };
$('qVerify').onclick = $('bRunVerify').onclick = () => { void runVerifyParity(openBenchTab); };
$('qSelfTest').onclick = $('bRunSelf').onclick = () => { void runSelfTest(openBenchTab); };
$('qShapes').onclick = $('bRunShapes').onclick = () => { void runBenchShapes(openBenchTab); };

$<HTMLInputElement>('uf').onchange = async (e) => {
  const files = Array.from((e.target as HTMLInputElement).files ?? []);
  if (!files.length) return;
  let firstModel = '';
  for (const f of files) {
    if (f.name.endsWith('.sil')) {
      const hdrBuf = await f.slice(0, 64).arrayBuffer();
      const hdr = probeSilHeader(hdrBuf);
      if (!hdr) { pushToast('Invalid .sil', `${f.name} failed SIL1 magic check`, 'err'); continue; }
      const nm = f.name.slice(0, -4);
      if (f.size <= MAX_PINNED_SIL_BYTES) {
        app.blobCache.set(f.name, await readLocalFileWithIo(f));
        app.localFileCache.delete(f.name);
      } else {
        app.localFileCache.set(f.name, f);
        app.blobCache.delete(f.name);
      }
      app.catalogModels = app.catalogModels.filter((m) => m.name !== nm);
      app.catalogModels.unshift({
        name: nm, file: f.name, bytes: f.size, vocab: hdr.vocab, dModel: hdr.dModel,
        nLayers: hdr.nLayers, quant: QUANT_NAMES[hdr.quant], flags: hdr.flags,
      });
      if (!firstModel) firstModel = nm;
      consolePrint(`[IO] Registered local model ${f.name} (d=${hdr.dModel} L=${hdr.nLayers} V=${hdr.vocab} ${QUANT_NAMES[hdr.quant]} ${fmtBytes(f.size)})`);
    } else if (f.name.endsWith('.silbpe')) {
      const ab = await readLocalFileWithIo(f);
      const hdr = probeBpeHeader(ab);
      if (!hdr) { pushToast('Invalid .silbpe', `${f.name} failed BPE1/BPE2 magic check`, 'err'); continue; }
      app.blobCache.set(f.name, ab);
      app.catalogBpes = app.catalogBpes.filter((b) => b.name !== f.name);
      app.catalogBpes.unshift({ name: f.name, bytes: ab.byteLength, vocab: hdr.vocab });
      consolePrint(`[IO] Loaded local tokenizer ${f.name} (V=${hdr.vocab}, ${fmtBytes(ab.byteLength)})`);
    }
  }
  renderCatalogPanel();
  if (firstModel) {
    $<HTMLSelectElement>('r_mod').value = firstModel;
    await switchModel(firstModel);
  }
};

$('btnRefreshCat').onclick = () => { void loadCatalog(); };
$('btnFetchUrl').onclick = async () => {
  const rawU = $<HTMLInputElement>('fetchUrl').value.trim();
  if (!rawU || app.busy) return;
  const u = rawU.startsWith('/models/')
    ? `${URLS.models}${rawU.slice('/models/'.length)}`
    : rawU.startsWith('models/')
      ? `${URLS.models}${rawU.slice('models/'.length)}`
      : rawU;
  const base = u.split('?')[0].split('/').pop() || 'downloaded.sil';
  try {
    if (base.endsWith('.silbpe')) {
      const ab = await fetchBufferWithIo(u, base);
      const hdr = probeBpeHeader(ab);
      if (!hdr) throw new Error('Not a valid .silbpe file');
      app.blobCache.set(base, ab);
      app.catalogBpes = app.catalogBpes.filter((b) => b.name !== base);
      app.catalogBpes.unshift({ name: base, bytes: ab.byteLength, vocab: hdr.vocab, url: u });
      renderCatalogPanel();
      $<HTMLSelectElement>('r_bpe').value = base;
      await switchTokenizer(base);
      pushToast('Tokenizer Fetched', `${base} (V=${hdr.vocab})`, 'ok');
    } else {
      let streamed = 0;
      const t0 = performance.now();
      let src: SilInput | null = await silSourceFromUrl(u, {
        onReadBytes: (delta, total) => {
          streamed += delta;
          app.accNetBytes += delta;
          const mbs = (streamed / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
          app.activeIo = { op: 'FETCH', name: base, done: streamed, total, mbs, ok: true, active: total > 0 && streamed < total };
        },
      });
      const cfg = await readSilConfig(src);
      const file = base.endsWith('.sil') ? base : base + '.sil';
      const nm = file.slice(0, -4);
      const byteLen = src.byteLength;
      if (byteLen <= MAX_PINNED_SIL_BYTES) {
        const ab = isSilByteSource(src) ? await src.sliceBytes(0, byteLen) : src;
        app.blobCache.set(file, ab);
        src = ab;
      }
      app.catalogModels = app.catalogModels.filter((m) => m.name !== nm);
      app.catalogModels.unshift({
        name: nm, file, bytes: byteLen, vocab: cfg.vocab, dModel: cfg.dModel,
        nLayers: cfg.nLayers, quant: QUANT_NAMES[cfg.quant], flags: cfg.flags, url: u,
      });
      renderCatalogPanel();
      $<HTMLSelectElement>('r_mod').value = nm;
      app.silName = file;
      app.model = { cfg };
      app.modelActiveBytes = activeBytesFromConfig(cfg);
      await instantiateActiveEngine(src);
      src = null;
      app.activeIo = null;
      pushToast('Model Fetched', `${file} (${fmtBytes(byteLen)})`, 'ok');
    }
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Fetch failed: ${msg}`);
    pushToast('Fetch Failed', msg, 'err');
  }
};

window.addEventListener('resize', drawPerf);
if (typeof ResizeObserver !== 'undefined') new ResizeObserver(drawPerf).observe($('tmPanel'));

function setComputeBadge(id: string, present: boolean, tip: string): void {
  const el = $(id);
  el.classList.toggle('on', present);
  el.classList.toggle('off', !present);
  el.dataset.present = present ? '1' : '0';
  el.title = tip;
}

async function boot(): Promise<void> {
  const hasWasm = typeof WebAssembly === 'object';
  const [gi, wn] = await Promise.all([
    hasGpuApi ? describeWebGpu() : Promise.resolve(null),
    probeWebNnDevices(),
  ]);
  app.gpuInfo = gi;
  app.hasGpu = Boolean(gi);
  app.webnnCaps = wn;
  syncAvailableBackendOptions();

  const wnDevices = (['cpu', 'gpu', 'npu'] as const).filter((d) => Boolean(wn[d])).map((d) => d.toUpperCase());
  const diag = !app.hasGpu ? diagnoseWebGpuUnavailable(hasGpuApi) : null;
  if (app.hasGpu) {
    const parts = [gi?.vendor, gi?.architecture, gi?.description].filter(Boolean);
    app.gpuLabel = parts.length ? parts.join(' ') : 'WebGPU Hardware';
  } else {
    app.gpuLabel = 'None';
  }

  setComputeBadge('b_wasm', hasWasm, hasWasm ? `WebAssembly (wasm32): available (${cpuThreads} logical cores)` : 'WebAssembly: unavailable');
  setComputeBadge('b_webgpu', app.hasGpu, app.hasGpu ? `WebGPU: available (${app.gpuLabel})` : `WebGPU: unavailable (${diag?.message ?? 'no adapter'})`);
  setComputeBadge('b_wn_cpu', Boolean(wn.cpu), wn.cpu ? 'WebNN CPU (MLContext "cpu"): available' : 'WebNN CPU: unavailable');
  setComputeBadge('b_wn_gpu', Boolean(wn.gpu), wn.gpu ? 'WebNN GPU (MLContext "gpu"): available' : 'WebNN GPU: unavailable');
  setComputeBadge('b_wn_npu', Boolean(wn.npu), wn.npu ? 'WebNN NPU (MLContext "npu"): available' : 'WebNN NPU: unavailable');
  $('hwBadges').dataset.ready = '1';
  drawPerf();

  if (!app.hasGpu && diag) {
    const gw = $('gpuWarn');
    gw.classList.remove('hide');
    gw.innerHTML = `<span>${esc(diag.message)}</span>` +
      (diag.httpsUrl ? `<a href="${esc(diag.httpsUrl)}" style="background:#238636;border:1px solid #2ea043;color:#fff;padding:4px 9px;border-radius:4px;text-decoration:none;font-weight:700;white-space:nowrap">Switch to HTTPS</a>` : '');
    consolePrint(`[WARN] ${diag.message}`);
    if (wnDevices.length) consolePrint(`[INIT] WebNN available devices: ${wnDevices.join(', ')}`);
  } else {
    consolePrint(`[INIT] WebGPU adapter: ${app.gpuLabel}${wnDevices.length ? ` | WebNN: ${wnDevices.join('/')}` : ''} | CPU logical cores: ${cpuThreads}`);
  }

  await loadCatalog();
  const def = app.catalogModels.some((m) => m.name === DEFAULT_MODEL) ? DEFAULT_MODEL : (app.catalogModels[0]?.name ?? '');
  if (def) {
    $<HTMLSelectElement>('r_mod').value = def;
    await switchModel(def);
  } else {
    setBusyState(false, 'IDLE', 'Ready — load a .sil model');
  }
}

setInterval(perfTick, 250);
drawPerf();
void boot();
