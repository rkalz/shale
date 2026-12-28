// Catalog discovery, streaming HTTP/local asset I/O, tokenizer matching, and engine lifecycle.
import { createEngine } from '../../backends/web_registry.js';
import type { Backend, HybridSplit } from '../../backends/web_backend.js';
import {
  QUANT_NAMES, activeBytesFromConfig, isSilByteSource, readSilConfig, silSourceFromBlob, silSourceFromUrl,
  type SilInput,
} from '../../core/web_silicon_format.js';
import { loadAssets, URLS } from './web_host.js';
import { WebTokenizer } from '../../backends/wasm/wasm_tokenizer.js';
import {
  $, KNOWN_BPES, KNOWN_MODELS, MAX_PINNED_SIL_BYTES, app, consolePrint, currentMemoryMb, esc, fmtBytes,
  pushToast, tel, yieldFrame, type BpeMeta, type IoTransfer, type ModelMeta,
} from './web_app_state.js';
import { drawLayers, drawPerf, updateProfilePanel } from './web_app_charts.js';

export async function fetchBufferWithIo(url: string, label: string): Promise<ArrayBuffer> {
  const cached = app.blobCache.get(label);
  if (cached) return cached;
  const t0 = performance.now();
  const io: IoTransfer = { op: 'FETCH', name: label, done: 0, total: 0, mbs: 0, ok: false, active: true };
  app.activeIo = io;
  try {
    const r = await fetch(url, { cache: 'no-store' });
    if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
    io.total = Number(r.headers.get('content-length') ?? 0);
    if (!r.body) {
      const ab = await r.arrayBuffer();
      io.done = ab.byteLength;
      app.accNetBytes += ab.byteLength;
      io.mbs = (ab.byteLength / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
      io.ok = true;
      return ab;
    }
    const reader = r.body.getReader();
    let direct: Uint8Array | null = io.total > 0 ? new Uint8Array(io.total) : null;
    const chunks: Uint8Array[] = [];
    let lastDraw = performance.now();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        if (direct) {
          if (io.done + value.byteLength <= direct.byteLength) {
            direct.set(value, io.done);
          } else {
            chunks.push(direct.subarray(0, io.done), value);
            direct = null;
          }
        } else {
          chunks.push(value);
        }
        io.done += value.byteLength;
        app.accNetBytes += value.byteLength;
        io.mbs = (io.done / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
        if (performance.now() - lastDraw > 80) {
          drawPerf();
          lastDraw = performance.now();
        }
      }
    }
    if (direct && io.done === direct.byteLength) {
      io.ok = true;
      return direct.buffer as ArrayBuffer;
    }
    if (direct) {
      io.ok = true;
      return direct.buffer.slice(0, io.done) as ArrayBuffer;
    }
    const out = new Uint8Array(io.done);
    let off = 0;
    let sinceYield = 0;
    for (const c of chunks) {
      out.set(c, off);
      off += c.byteLength;
      sinceYield += c.byteLength;
      if (sinceYield >= 32 * 1024 * 1024) {
        sinceYield = 0;
        await yieldFrame();
      }
    }
    io.ok = true;
    return out.buffer;
  } finally {
    io.active = false;
    app.activeIo = null;
    app.ioHistory.unshift({ ...io });
    if (app.ioHistory.length > 12) app.ioHistory.pop();
    drawPerf();
  }
}

export function setBusyState(isBusy: boolean, job: string, status: string): void {
  app.busy = isBusy;
  app.activeJob = job;
  app.statusText = status;
  $<HTMLButtonElement>('btnStop').disabled = !isBusy;
  const dis = isBusy || !app.eng;
  for (const id of ['btnGen', 'qBench', 'qVerify', 'qProf', 'bRunBench', 'bRunVerify', 'bRunProf', 'btnInlineProf']) {
    $<HTMLButtonElement>(id).disabled = dis;
  }
  for (const id of ['qSelfTest', 'qSuite', 'qShapes', 'bRunSuite', 'bSuitePreset', 'bRunShapes', 'bShapesScope', 'bRunSelf', 'r_mod', 'r_bpe', 'r_bk']) {
    $<HTMLElement>(id).toggleAttribute('disabled', isBusy);
  }
  $<HTMLButtonElement>('bDlSuiteMd').disabled = isBusy || !app.lastBenchReport;
  $<HTMLButtonElement>('bDlSuiteJson').disabled = isBusy || !app.lastBenchReport;
  drawPerf();
}

export function bestBpeForModel(m: ModelMeta): string {
  const exact = app.catalogBpes.find((b) => b.name === `${m.name}.silbpe`);
  if (exact) return exact.name;
  if (m.vocab) {
    if (m.vocab === 8192) {
      const v8 = app.catalogBpes.find((b) => b.name.includes('8k') && b.vocab === 8192);
      if (v8) return v8.name;
    }
    if (m.vocab === 4096) {
      const wantOrg = m.name.includes('organic');
      const org = app.catalogBpes.find((b) => (wantOrg ? b.name.includes('organic') : b.name === 'tokenizer.silbpe') && b.vocab === 4096);
      if (org) return org.name;
    }
    const byVocab = app.catalogBpes.find((b) => b.vocab === m.vocab);
    if (byVocab) return byVocab.name;
  }
  return app.catalogBpes[0]?.name ?? '';
}

export function updateBpeMismatchBanner(): boolean {
  const warnEl = $('bpeWarn');
  const bpeSel = $<HTMLSelectElement>('r_bpe');
  if (!app.model || !app.tok) {
    warnEl.classList.add('hide');
    bpeSel.classList.remove('err');
    return false;
  }
  const mismatch = app.tok.vocab !== app.model.cfg.vocab;
  bpeSel.classList.toggle('err', mismatch);
  if (mismatch) {
    warnEl.textContent = `Tokenizer vocab mismatch: ${app.bpeName} has V=${app.tok.vocab}, but ${app.silName} requires V=${app.model.cfg.vocab}. Select a matching .silbpe.`;
    warnEl.classList.remove('hide');
  } else {
    warnEl.classList.add('hide');
  }
  return mismatch;
}

export function renderCatalogPanel(): void {
  const modSel = $<HTMLSelectElement>('r_mod');
  const prevMod = modSel.value;
  modSel.innerHTML = app.catalogModels.map((m) => {
    const tag = [m.quant, m.bytes ? fmtBytes(m.bytes) : ''].filter(Boolean).join(', ');
    return `<option value="${esc(m.name)}">${esc(m.name)}${tag ? ` (${esc(tag)})` : ''}</option>`;
  }).join('');
  if (prevMod && app.catalogModels.some((m) => m.name === prevMod)) modSel.value = prevMod;

  const bpeSel = $<HTMLSelectElement>('r_bpe');
  const prevBpe = bpeSel.value;
  bpeSel.innerHTML = app.catalogBpes.map((b) => `<option value="${esc(b.name)}">${esc(b.name)} (V=${b.vocab})</option>`).join('');
  if (prevBpe && app.catalogBpes.some((b) => b.name === prevBpe)) bpeSel.value = prevBpe;

  const rows: string[] = [];
  for (const m of app.catalogModels) {
    const active = app.silName === m.file || app.silName === m.name + '.sil';
    const meta = [m.dModel ? `d=${m.dModel}` : '', m.nLayers ? `L=${m.nLayers}` : '', m.quant ?? '', m.vocab ? `V=${m.vocab}` : '', fmtBytes(m.bytes)].filter(Boolean).join(' · ');
    rows.push(`<div class="lan-it"><span><b>${esc(m.file)}</b> <span class="sub">${esc(meta)}</span></span>` +
      `<button data-load-mod="${esc(m.name)}" class="${active ? 'act' : ''}">${active ? 'Loaded' : 'Load'}</button></div>`);
  }
  for (const b of app.catalogBpes) {
    rows.push(`<div class="lan-it"><span class="sub">[BPE] ${esc(b.name)} · V=${b.vocab} · ${fmtBytes(b.bytes)}</span>` +
      `<button data-load-bpe="${esc(b.name)}">Use BPE</button></div>`);
  }
  $('catList').innerHTML = rows.join('') || '<span class="sub">No models discovered.</span>';
  $('catList').querySelectorAll<HTMLButtonElement>('[data-load-mod]').forEach((btn) => {
    btn.onclick = () => {
      const nm = btn.dataset.loadMod!;
      $<HTMLSelectElement>('r_mod').value = nm;
      void switchModel(nm);
    };
  });
  $('catList').querySelectorAll<HTMLButtonElement>('[data-load-bpe]').forEach((btn) => {
    btn.onclick = () => {
      const nm = btn.dataset.loadBpe!;
      $<HTMLSelectElement>('r_bpe').value = nm;
      void switchTokenizer(nm);
    };
  });
}

export async function loadCatalog(): Promise<void> {
  try {
    const r = await fetch(URLS.models + 'manifest.json', { cache: 'no-store' });
    if (r.ok) {
      const d = (await r.json()) as { models?: ModelMeta[]; bpes?: BpeMeta[] };
      if (d.models?.length) {
        app.catalogModels = d.models.map((m) => ({ ...m, file: m.file || `${m.name}.sil`, url: `${URLS.models}${m.file || m.name + '.sil'}` }));
      }
      if (d.bpes?.length) {
        app.catalogBpes = d.bpes.map((b) => ({ ...b, url: `${URLS.models}${b.name}` }));
      }
    }
  } catch { /* fall through */ }
  if (!app.catalogModels.length) {
    app.catalogModels = KNOWN_MODELS.map((m) => ({ ...m, url: `${URLS.models}${m.file}` }));
  }
  if (!app.catalogBpes.length) {
    app.catalogBpes = KNOWN_BPES.map((b) => ({ ...b, url: `${URLS.models}${b.name}` }));
  }
  renderCatalogPanel();
}

export async function loadTokenizerByName(name: string): Promise<void> {
  if (!name) { app.tok = null; app.bpeName = ''; return; }
  app.assets ??= await loadAssets();
  const meta = app.catalogBpes.find((b) => b.name === name);
  const url = meta?.url ?? `${URLS.models}${name}`;
  const ab = app.blobCache.get(name) ?? await fetchBufferWithIo(url, name);
  app.blobCache.set(name, ab);
  app.tok = await WebTokenizer.create(app.assets.bpeWasm, ab);
  app.bpeName = name;
  consolePrint(`[BPE] Loaded ${name} (vocab=${app.tok.vocab}, mode=${['BPE1', 'GPT2', 'SPM'][app.tok.mode] ?? app.tok.mode}, chat=${['Shale', 'ChatML', 'Zephyr'][app.tok.chatStyle] ?? app.tok.chatStyle})`);
  updateBpeMismatchBanner();
}

export async function readLocalFileWithIo(f: File): Promise<ArrayBuffer> {
  const t0 = performance.now();
  app.activeIo = { op: 'LOCAL', name: f.name, done: 0, total: f.size, mbs: 0, ok: false, active: true };
  drawPerf();
  const ab = await f.arrayBuffer();
  app.accNetBytes += ab.byteLength;
  const mbs = (ab.byteLength / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
  app.activeIo = null;
  app.ioHistory.unshift({ op: 'LOCAL', name: f.name, done: ab.byteLength, total: ab.byteLength, mbs, ok: true, active: false });
  return ab;
}

export async function resolveModelInput(fileOrName: string): Promise<SilInput> {
  const meta = app.catalogModels.find((m) => m.file === fileOrName || m.name === fileOrName || `${m.name}.sil` === fileOrName);
  const file = meta?.file ?? (fileOrName.endsWith('.sil') ? fileOrName : `${fileOrName}.sil`);
  if (app.silBuf && app.silName === file) return app.silBuf;
  const cached = app.blobCache.get(file);
  if (cached) return cached;
  const localFile = app.localFileCache.get(file);
  if (localFile) {
    if (localFile.size <= MAX_PINNED_SIL_BYTES) return readLocalFileWithIo(localFile);
    let streamed = 0;
    const t0 = performance.now();
    return silSourceFromBlob(localFile, (delta) => {
      streamed += delta;
      app.accNetBytes += delta;
      const mbs = (streamed / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
      app.activeIo = { op: 'LOCAL', name: localFile.name, done: streamed, total: localFile.size, mbs, ok: true, active: streamed < localFile.size };
      if (streamed >= localFile.size) {
        app.ioHistory.unshift({ ...app.activeIo, active: false });
        if (app.ioHistory.length > 12) app.ioHistory.pop();
        app.activeIo = null;
      }
    });
  }
  const url = meta?.url ?? `${URLS.models}${file}`;
  if ((meta?.bytes ?? 0) > MAX_PINNED_SIL_BYTES) {
    let streamed = 0;
    const t0 = performance.now();
    return silSourceFromUrl(url, {
      expectedBytes: meta?.bytes,
      onReadBytes: (delta, total) => {
        streamed += delta;
        app.accNetBytes += delta;
        const mbs = (streamed / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
        app.activeIo = { op: 'FETCH', name: file, done: streamed, total, mbs, ok: true, active: total > 0 && streamed < total };
        if (total > 0 && streamed >= total) {
          app.ioHistory.unshift({ ...app.activeIo, active: false });
          if (app.ioHistory.length > 12) app.ioHistory.pop();
          app.activeIo = null;
        }
      },
    });
  }
  return fetchBufferWithIo(url, file);
}

export async function instantiateActiveEngine(passedInput?: SilInput): Promise<void> {
  if (!app.silName || !app.model) return;
  const bk = $<HTMLSelectElement>('r_bk').value as Backend;
  const splitSpec: HybridSplit | undefined = bk === 'hybrid'
    ? ($<HTMLInputElement>('r_auto').checked ? 'auto' : +$<HTMLInputElement>('r_split').value)
    : undefined;
  setBusyState(true, 'LOAD', `Creating ${bk} engine for ${app.silName}…`);
  drawLayers();
  await yieldFrame();
  try {
    app.eng?.destroy?.();
    app.eng = null;
    tel.gauges.set('wasm.memory_bytes', 0);
    tel.gauges.set('gpu.buffer_bytes', 0);
    tel.gauges.set('webnn.buffer_bytes', 0);
    tel.gauges.set('webnn.device_type', '');
    app.assets ??= await loadAssets();
    const input = passedInput ?? await resolveModelInput(app.silName);
    const shouldDetach = input.byteLength > MAX_PINNED_SIL_BYTES;
    await yieldFrame();
    const t0 = performance.now();
    app.eng = await createEngine({
      backend: bk, sil: input, wasm: app.assets.wasm, wasmMt: app.assets.wasmMt, kernels: app.assets.kernels,
      split: splitSpec, telemetry: tel, detachHostBuffer: shouldDetach,
    });
    app.activeIo = null;
    if (shouldDetach || isSilByteSource(input)) {
      app.silBuf = null;
      app.blobCache.delete(app.silName);
    } else {
      app.silBuf = input;
    }
    const c = app.model.cfg;
    if (!app.lastProfile && app.eng.profileToken && (bk !== 'wasm' || app.modelActiveBytes <= 120 * 1024 * 1024)) {
      try {
        const profPos = Math.min(8, Math.max(0, c.maxSeq - 2));
        if (profPos > 0) {
          const warm = Array.from({ length: profPos }, (_, i) => 1 + (i % Math.max(1, c.vocab - 1)));
          await app.eng.prefill(warm, 0);
        }
        const p = await app.eng.profileToken(1, profPos);
        app.eng.resetKv();
        app.lastProfile = { tag: bk.toUpperCase(), pos: profPos, res: p };
        updateProfilePanel();
      } catch { /* non-fatal auto-profile fallback */ }
    }
    const loadMs = performance.now() - t0;
    const mem = currentMemoryMb();
    consolePrint(`[LOAD] ${app.silName} ready on ${app.eng.name} in ${loadMs.toFixed(0)} ms (d=${c.dModel} L=${c.nLayers} H=${c.nHeads}/${c.nKvHeads} hd=${c.headDim} ff=${c.dFf} V=${c.vocab} ${QUANT_NAMES[c.quant]} active=${fmtBytes(app.modelActiveBytes)} wasm=${mem.wasmMb.toFixed(1)}MB gpu=${mem.gpuMb.toFixed(1)}MB webnn=${mem.webnnMb.toFixed(1)}MB)`);
    setBusyState(false, 'IDLE', `Ready (${app.eng.name})`);
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Engine load failed: ${msg}`);
    pushToast('Engine Load Failed', msg, 'err');
    app.eng = null;
    setBusyState(false, 'IDLE', 'Engine load error');
  }
  drawLayers();
  renderCatalogPanel();
}

export async function switchModel(name: string): Promise<void> {
  const meta = app.catalogModels.find((m) => m.name === name);
  if (!meta) return;
  setBusyState(true, 'LOAD', `Fetching ${meta.file}…`);
  await yieldFrame();
  try {
    let silIn: SilInput | null = await resolveModelInput(meta.file);
    await yieldFrame();
    const cfg = await readSilConfig(silIn);
    app.silName = meta.file;
    app.model = { cfg };
    app.modelActiveBytes = activeBytesFromConfig(cfg);
    app.silBuf = !isSilByteSource(silIn) && silIn.byteLength <= MAX_PINNED_SIL_BYTES ? silIn : null;
    meta.vocab = cfg.vocab;
    meta.dModel = cfg.dModel;
    meta.nLayers = cfg.nLayers;
    meta.quant = QUANT_NAMES[cfg.quant];

    $<HTMLInputElement>('r_split').max = String(cfg.nLayers);
    $<HTMLInputElement>('r_split').value = String(Math.floor(cfg.nLayers / 2));
    drawLayers();

    const isChatModel = /sft|instruct|chat|tinyllama|smollm|hermes|llama/i.test(meta.name);
    $<HTMLInputElement>('r_chat').checked = isChatModel;
    if (isChatModel && $<HTMLInputElement>('pr').value === 'Once upon a time, there was a little ') {
      $<HTMLInputElement>('pr').value = 'Explain in two sentences why GPUs are good at matrix multiplication.';
    }

    const wantedBpe = bestBpeForModel(meta);
    if (wantedBpe) {
      $<HTMLSelectElement>('r_bpe').value = wantedBpe;
      if (app.bpeName !== wantedBpe || !app.tok || app.tok.vocab !== cfg.vocab) {
        await loadTokenizerByName(wantedBpe);
      } else {
        updateBpeMismatchBanner();
      }
    }
    app.lastProfile = null;
    updateProfilePanel();
    await instantiateActiveEngine(silIn);
    silIn = null;
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Cannot load ${meta.file}: ${msg}`);
    pushToast('Model Fetch Failed', msg, 'err');
    setBusyState(false, 'IDLE', 'Model load failed');
  }
}

export async function switchTokenizer(name: string): Promise<void> {
  try {
    await loadTokenizerByName(name);
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Tokenizer load failed: ${msg}`);
    pushToast('Tokenizer Error', msg, 'err');
  }
}
