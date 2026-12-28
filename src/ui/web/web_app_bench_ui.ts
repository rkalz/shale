// Single-model and multi-model benchmark suite runners and table renderers for the Shale Web UI.
import { createEngine } from '../../backends/web_registry.js';
import { describeWebGpuEnv, requestDevice } from '../../backends/webgpu/webgpu_device.js';
import { formatDecodeProfile, type Backend } from '../../backends/web_backend.js';
import {
  activeBytesFromConfig, isSilByteSource, probeSilHeader, readSilConfig,
} from '../../core/web_silicon_format.js';
import { loadAssets, URLS } from './web_host.js';
import {
  runBench, resolveSuiteModels, type BenchRecord, type ModelInput, type Ref, type SuitePreset,
} from '../../bench/web_bench.js';
import { renderReport } from '../../bench/web_report.js';
import {
  $, app, consolePrint, esc, fmtBytes, getBenchBackends, pushToast, recordComputeSample, yieldFrame,
} from './web_app_state.js';
import { drawLayers, drawPerf, updateProfilePanel } from './web_app_charts.js';
import { instantiateActiveEngine, resolveModelInput, setBusyState } from './web_app_catalog.js';

export function renderBenchRecordsHtml(title: string, records: BenchRecord[]): string {
  const valid = records.filter((r) => !r.error && r.decodeTokPerSec);
  const mx = Math.max(1, ...valid.map((r) => r.decodeTokPerSec!));
  const hdr = `<div class="sec-lbl"><span>${esc(title)}</span><span class="sub" style="text-transform:none;font-weight:400">decode tok/s · ms/tok · prefill · eff. GB/s</span></div>`;
  const rows = records.map((r) => {
    const lbl = `${r.model ? r.model + ' / ' : ''}${r.backend}${r.split === 'auto' ? ' (auto)' : r.split !== undefined ? ` (${r.split}G)` : ''}`;
    if (r.error) {
      const isSkip = r.error.startsWith('SKIP');
      return `<div class="pbar"><div class="k wide">${esc(lbl)}</div><div style="color:${isSkip ? '#d29922' : '#f85149'}">${esc(r.error)}</div></div>`;
    }
    const tps = r.decodeTokPerSec ?? 0;
    const ms = tps > 0 ? 1000 / tps : 0;
    const pre = r.prefillTokPerSec ?? 0;
    const gbs = r.effectiveGBs ?? 0;
    const col = r.backend === 'webgpu' ? '#3fb950'
      : r.backend === 'wasm' ? '#58a6ff'
      : r.backend === 'webnn-npu' ? '#ffa657'
      : r.backend === 'webnn-gpu' ? '#39d353'
      : r.backend === 'webnn-cpu' ? '#d2a8ff'
      : '#f778ba';
    const ver = r.verify ? (r.verify.pass ? ' · EXACT' : ' · FAIL') : '';
    return `<div class="pbar"><div class="k wide" title="${esc(lbl)}">${esc(lbl)}</div>` +
      `<div class="t"><i style="width:${(100 * tps / mx).toFixed(1)}%;background:${col}"></i></div>` +
      `<div class="v wide">${tps.toFixed(1)} tok/s · ${ms.toFixed(2)}ms · ${pre.toFixed(0)} pre · ${gbs.toFixed(2)} GB/s${ver}</div></div>`;
  }).join('');
  return hdr + rows;
}

export function renderMultiModelSuiteHtml(title: string, records: BenchRecord[], progressNote?: string): string {
  const models = [...new Set(records.map((r) => r.model))];
  const prog = progressNote ? `<div class="sub" style="color:#58a6ff;margin-bottom:2px">${esc(progressNote)}</div>` : '';
  if (models.length === 0) return prog + `<span class="sub">Initializing ${esc(title)}…</span>`;

  const allCols: { key: Backend; label: string; color: string }[] = [
    { key: 'wasm', label: 'WASM', color: '#58a6ff' },
    { key: 'webgpu', label: 'WebGPU', color: '#3fb950' },
    { key: 'hybrid', label: 'Hybrid', color: '#f778ba' },
    { key: 'webnn-cpu', label: 'WebNN CPU', color: '#d2a8ff' },
    { key: 'webnn-gpu', label: 'WebNN GPU', color: '#39d353' },
    { key: 'webnn-npu', label: 'WebNN NPU', color: '#ffa657' },
  ];
  const colDefs = allCols.filter((c) => c.key === 'wasm' || records.some((r) => r.backend === c.key));

  const tblRows = models.map((m) => {
    const recs = records.filter((r) => r.model === m);
    const first = recs[0];
    const skipOnly = recs.every((r) => r.error?.startsWith('SKIP'));
    const shapeStr = first.layers > 0 ? `${first.quant} d=${first.dModel} L=${first.layers}` : first.quant;
    const actStr = first.activeBytes > 0 ? `${(first.activeBytes / 1048576).toFixed(1)} MB` : '–';
    if (skipOnly) {
      return `<tr><td>${esc(m)}</td><td>${esc(shapeStr)}</td><td>${actStr}</td><td colspan="${colDefs.length + 3}" style="text-align:left;color:#d29922">${esc(first.error!)}</td></tr>`;
    }
    const w = recs.find((r) => r.backend === 'wasm' && !r.error);
    const valid = recs.filter((r) => !r.error && r.decodeTokPerSec);
    const best = valid.length ? valid.reduce((a, b) => (b.decodeTokPerSec! > a.decodeTokPerSec! ? b : a)) : undefined;
    const peakGbs = valid.length ? Math.max(...valid.map((r) => r.effectiveGBs ?? 0)) : 0;
    const accel = valid.filter((r) => r.backend !== 'wasm');
    const bestAccel = accel.length ? Math.max(...accel.map((r) => r.decodeTokPerSec!)) : 0;
    const ratio = w?.decodeTokPerSec && bestAccel > 0 ? bestAccel / w.decodeTokPerSec : 0;
    const vsCell = ratio > 0
      ? `<span style="color:${ratio >= 1.05 ? '#3fb950' : '#8b949e'};font-weight:${ratio >= 1.05 ? 700 : 400}">${ratio.toFixed(2)}×</span>`
      : '–';
    const verRecs = recs.filter((r) => r.verify);
    const verCell = verRecs.length === 0 ? '<span style="color:#8b949e">–</span>'
      : verRecs.every((r) => r.verify!.pass)
        ? '<span style="color:#3fb950;font-weight:700">EXACT</span>'
        : '<span style="color:#f85149;font-weight:700">FAIL</span>';
    const cellFor = (cd: { key: Backend; color: string }): string => {
      const r = cd.key === 'hybrid'
        ? recs.find((x) => x.backend === 'hybrid' && (x.split === 'auto' || x.split === undefined) && !x.error)
        : recs.find((x) => x.backend === cd.key && !x.error);
      const errRec = !r ? recs.find((x) => x.backend === cd.key && x.error) : undefined;
      if (errRec?.error) return `<span style="color:${errRec.error.startsWith('SKIP') ? '#d29922' : '#f85149'}">${errRec.error.startsWith('SKIP') ? 'SKIP' : 'ERR'}</span>`;
      if (!r?.decodeTokPerSec) return '<span style="color:#484f58">…</span>';
      const win = r === best;
      return `<span style="${win ? `color:${cd.color};font-weight:700` : ''}">${r.decodeTokPerSec.toFixed(1)}</span>`;
    };
    return `<tr><td>${esc(m)}</td><td>${esc(shapeStr)}</td><td>${actStr}</td>` +
      colDefs.map((cd) => `<td>${cellFor(cd)}</td>`).join('') +
      `<td>${vsCell}</td><td>${peakGbs > 0 ? peakGbs.toFixed(2) + ' GB/s' : '–'}</td><td>${verCell}</td></tr>`;
  }).join('');

  const hdrCols = colDefs.map((cd) => `<th>${esc(cd.label)}</th>`).join('');
  const tbl = `<div class="sec-lbl"><span>${esc(title)} (${models.length} model${models.length === 1 ? '' : 's'})</span><span class="sub" style="text-transform:none;font-weight:400">decode tok/s · speedup · peak stream BW</span></div>` +
    prog +
    `<table class="suite-tbl"><thead><tr><th>Model</th><th>Shape</th><th>Active</th>${hdrCols}<th>vs WASM</th><th>Peak BW</th><th>Parity</th></tr></thead><tbody>${tblRows}</tbody></table>`;
  return tbl + renderBenchRecordsHtml('Per-Backend Breakdown', records);
}

export function downloadBlob(filename: string, text: string, mime: string): void {
  const a = document.createElement('a');
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function exportLastReportMd(): void {
  if (!app.lastBenchReport) return;
  const { md } = renderReport(app.lastBenchReport);
  downloadBlob(`shale-web-bench-${app.lastBenchReport.label || 'suite'}.md`, md + '\n', 'text/markdown');
}

export function exportLastReportJson(): void {
  if (!app.lastBenchReport) return;
  downloadBlob(`shale-web-bench-${app.lastBenchReport.label || 'suite'}.json`, JSON.stringify(app.lastBenchReport, null, 2), 'application/json');
}

export async function runModelBench(openBenchTab: () => void): Promise<void> {
  if (!app.silName || !app.model || app.busy) return;
  app.abort = new AbortController();
  const sweep = $<HTMLInputElement>('bSweep').checked;
  const doVerify = $<HTMLInputElement>('bVerifySuite').checked;
  openBenchTab();
  setBusyState(true, 'BENCH', `Benchmarking ${app.silName}…`);
  consolePrint(`\n=== [WEB RUN] BENCH (${app.silName}) ===`);
  $('benchVis').innerHTML = `<span class="sub">Benchmarking ${esc(app.silName)} across active backends…</span>`;
  try {
    app.assets ??= await loadAssets();
    const device = app.hasGpu ? await requestDevice() : null;
    app.eng?.destroy?.();
    app.eng = null;
    const benchBuf = await resolveModelInput(app.silName);

    const backends: Backend[] = getBenchBackends();
    const promptTok = Math.min(16, Math.floor(app.model.cfg.maxSeq / 4));
    const decTok = Math.min(32, app.model.cfg.maxSeq - promptTok - 2);
    const modelBase = app.silName.replace(/\.sil$/, '');
    let extRef: Ref | undefined;
    if (doVerify) {
      try {
        const rr = await fetch(`${URLS.refs}${modelBase}.ref.json`);
        if (rr.ok) extRef = (await rr.json()) as Ref;
      } catch { /* fall back to WASM C99 reference */ }
    }
    const rep = await runBench({
      models: [{ name: modelBase, sil: benchBuf, ref: extRef }],
      backends,
      hybridSplits: sweep ? 'sweep' : 'auto',
      promptTokens: promptTok,
      decodeTokens: decTok,
      warmupTokens: 4,
      repeats: 1,
      profileTokens: 2,
      verifyAgainstWasm: doVerify,
      env: await describeWebGpuEnv(device),
      signal: app.abort.signal,
      yieldEveryMs: 20,
      onToken: ({ backend, ms, activeBytes: ab, tel: t }) => {
        app.curLiveTokS = ms > 0 ? 1000 / ms : 0;
        recordComputeSample(backend, ms, ab, t);
        if (app.liveDispatch && app.liveDispatch.backend === 'hybrid') drawLayers();
      },
      onRecord: (rec, soFar) => {
        if (rec.decodeTokPerSec && rec.decodeTokPerSec > app.lastDecodeTokS) app.lastDecodeTokS = rec.decodeTokPerSec;
        if (rec.prefillTokPerSec && rec.prefillTokPerSec > app.lastPrefillTokS) app.lastPrefillTokS = rec.prefillTokPerSec;
        if (rec.profile) {
          const tag = rec.backend.toUpperCase();
          app.lastProfile = { tag, pos: 16, res: rec.profile };
          updateProfilePanel();
          consolePrint(formatDecodeProfile(tag, 16, rec.profile));
        }
        $('benchVis').innerHTML = renderBenchRecordsHtml(`Benchmark — ${app.silName}`, soFar.map((r) => ({ ...r, model: '' })));
      },
      createEngine: async (backend, sil, split, t) => {
        const hdr = isSilByteSource(sil) ? await readSilConfig(sil) : probeSilHeader(sil);
        app.liveDispatch = { backend, nLayers: hdr?.nLayers ?? app.model!.cfg.nLayers, quant: hdr?.quant, split, eng: null, modelName: modelBase, tel: t };
        drawLayers();
        const created = await createEngine({ backend, sil, wasm: app.assets!.wasm, wasmMt: app.assets!.wasmMt, kernels: app.assets!.kernels, device, split, telemetry: t });
        app.liveDispatch.eng = created;
        drawLayers();
        return created;
      },
      log: (line) => consolePrint(`[BENCH] ${line}`),
    });
    rep.label = `bench-${modelBase}`;
    app.lastBenchReport = rep;

    const selBk = $<HTMLSelectElement>('r_bk').value as Backend;
    const matchProf = rep.records.find((r) => r.backend === selBk && r.profile);
    if (matchProf?.profile) app.lastProfile = { tag: selBk.toUpperCase(), pos: 16, res: matchProf.profile };
    updateProfilePanel();
    $('benchVis').innerHTML = renderBenchRecordsHtml(`Benchmark — ${app.silName}`, rep.records.map((r) => ({ ...r, model: '' })));
    const best = rep.records.filter((r) => r.decodeTokPerSec).sort((a, b) => (b.decodeTokPerSec! - a.decodeTokPerSec!))[0];
    if (best) pushToast('BENCH Finished', `Peak ${best.decodeTokPerSec!.toFixed(1)} tok/s (${best.backend}, ${best.effectiveGBs?.toFixed(2)} GB/s)`, 'ok');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[BENCH] ${msg}`);
    if (msg !== 'cancelled') pushToast('BENCH Failed', msg, 'err');
  } finally {
    app.curLiveTokS = 0;
    app.liveDispatch = null;
    await instantiateActiveEngine();
  }
}

export async function runFullModelSuite(openBenchTab: () => void): Promise<void> {
  if (app.busy || !app.catalogModels.length) return;
  app.abort = new AbortController();
  const preset = $<HTMLSelectElement>('bSuitePreset').value as SuitePreset;
  const doVerify = $<HTMLInputElement>('bVerifySuite').checked;
  const suiteNames = resolveSuiteModels(preset, app.catalogModels);
  if (!suiteNames.length) {
    pushToast('No Models Available', 'Fetch or load .sil models first', 'err');
    return;
  }

  const presetLabel = preset === 'canonical' ? 'Canonical Suite' : preset === 'shale' ? 'Shale Release Suite' : 'All Catalog Models';
  openBenchTab();
  setBusyState(true, 'BENCH-SUITE', `Running ${presetLabel} (${suiteNames.length} models)…`);
  consolePrint(`\n===========================================================================`);
  consolePrint(` Shale Multi-Model Benchmark Suite — ${presetLabel} (${suiteNames.length} models)`);
  consolePrint(` Models: ${suiteNames.join(', ')}`);
  consolePrint(`===========================================================================`);
  $('benchVis').innerHTML = `<span class="sub">Preparing ${esc(presetLabel)}: ${esc(suiteNames.join(', '))}…</span>`;
  await yieldFrame();

  const savedSilName = app.silName;
  const savedSilBuf = app.silBuf;
  try {
    app.assets ??= await loadAssets();
    const device = app.hasGpu ? await requestDevice() : null;
    app.eng?.destroy?.();
    app.eng = null;

    const backends: Backend[] = getBenchBackends();
    let curProgress = '';
    let curSuiteModel = '';

    const inputs: ModelInput[] = suiteNames.map((name, idx) => {
      const meta = app.catalogModels.find((m) => m.name === name)!;
      return {
        name,
        load: async () => {
          curProgress = `[${idx + 1}/${suiteNames.length}] Loading ${meta.file} (${fmtBytes(meta.bytes)})…`;
          app.statusText = `Suite ${curProgress}`;
          drawPerf();
          const buf = (savedSilBuf && (savedSilName === meta.file || savedSilName === `${name}.sil`))
            ? savedSilBuf
            : await resolveModelInput(meta.file);
          let ref: Ref | undefined;
          if (doVerify) {
            try {
              const rr = await fetch(`${URLS.refs}${name}.ref.json`);
              if (rr.ok) ref = (await rr.json()) as Ref;
            } catch { /* fall back to WASM C99 reference */ }
          }
          curProgress = `[${idx + 1}/${suiteNames.length}] Benchmarking ${name}…`;
          app.statusText = `Suite ${curProgress}`;
          drawPerf();
          return { sil: buf, ref };
        },
      };
    });

    const rep = await runBench({
      models: inputs,
      backends,
      hybridSplits: 'auto',
      promptTokens: 16,
      decodeTokens: 32,
      warmupTokens: 4,
      repeats: 1,
      profileTokens: 2,
      adaptiveTokens: true,
      verifyAgainstWasm: doVerify,
      env: await describeWebGpuEnv(device),
      signal: app.abort.signal,
      yieldEveryMs: 20,
      onModelStart: (name, idx, total) => {
        curSuiteModel = name;
        curProgress = `[${idx + 1}/${total}] ${name}…`;
        consolePrint(`\n--- [${idx + 1}/${total}] ${name} ---`);
      },
      onToken: ({ backend, ms, activeBytes: ab, tel: t }) => {
        app.curLiveTokS = ms > 0 ? 1000 / ms : 0;
        recordComputeSample(backend, ms, ab, t);
        if (app.liveDispatch && app.liveDispatch.backend === 'hybrid') drawLayers();
      },
      onRecord: (rec, soFar) => {
        if (rec.decodeTokPerSec) app.lastDecodeTokS = rec.decodeTokPerSec;
        if (rec.prefillTokPerSec) app.lastPrefillTokS = rec.prefillTokPerSec;
        if (rec.profile) {
          const tag = rec.backend.toUpperCase();
          app.lastProfile = { tag: `${rec.model} ${tag}`, pos: 15, res: rec.profile };
          updateProfilePanel();
          consolePrint(formatDecodeProfile(`${rec.model}:${tag}`, 15, rec.profile));
        }
        $('benchVis').innerHTML = renderMultiModelSuiteHtml(presetLabel, soFar, curProgress);
      },
      createEngine: async (backend, sil, split, t) => {
        const hdr = isSilByteSource(sil) ? await readSilConfig(sil) : probeSilHeader(sil);
        app.liveDispatch = { backend, nLayers: hdr?.nLayers ?? 0, quant: hdr?.quant, split, eng: null, modelName: curSuiteModel, tel: t };
        drawLayers();
        const created = await createEngine({ backend, sil, wasm: app.assets!.wasm, wasmMt: app.assets!.wasmMt, kernels: app.assets!.kernels, device, split, telemetry: t });
        app.liveDispatch.eng = created;
        drawLayers();
        return created;
      },
      log: (line) => consolePrint(`[SUITE] ${line}`),
    });

    rep.label = `suite-${preset}`;
    app.lastBenchReport = rep;
    $('benchVis').innerHTML = renderMultiModelSuiteHtml(presetLabel, rep.records);

    const okRecs = rep.records.filter((r) => !r.error && r.decodeTokPerSec);
    const peakTps = okRecs.length ? Math.max(...okRecs.map((r) => r.decodeTokPerSec!)) : 0;
    const peakBw = okRecs.length ? Math.max(...okRecs.map((r) => r.effectiveGBs ?? 0)) : 0;
    const verFails = rep.records.filter((r) => r.verify && !r.verify.pass).length;
    consolePrint(`\n[SUITE] Completed ${suiteNames.length} models (${okRecs.length} runs) | peak=${peakTps.toFixed(1)} tok/s | peak_bw=${peakBw.toFixed(2)} GB/s | verify_failures=${verFails}`);
    pushToast('Full Model Suite Complete', `${suiteNames.length} models · peak ${peakTps.toFixed(1)} tok/s · ${peakBw.toFixed(2)} GB/s`, verFails === 0 ? 'ok' : 'err');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[SUITE] ${msg}`);
    if (msg !== 'cancelled') pushToast('Model Suite Stopped', msg, 'err');
  } finally {
    app.curLiveTokS = 0;
    app.liveDispatch = null;
    app.silName = savedSilName;
    app.silBuf = savedSilBuf;
    if (app.silName) {
      const restoreIn = app.silBuf ?? await resolveModelInput(app.silName);
      const cfg = await readSilConfig(restoreIn);
      app.model = { cfg };
      app.modelActiveBytes = activeBytesFromConfig(cfg);
      await instantiateActiveEngine(restoreIn);
    } else {
      setBusyState(false, 'IDLE', 'Ready');
    }
  }
}
