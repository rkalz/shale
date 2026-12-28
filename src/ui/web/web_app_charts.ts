// High-DPI Task Manager chart renderer, layer dispatch map, and decode kernel profile UI.
import {
  DECODE_PROF_KEYS, fmtProfileMs, isWebNnBackend, type Backend, type ProfileResult,
} from '../../backends/web_backend.js';
import { FLAG, QUANT, QUANT_NAMES } from '../../core/web_silicon_format.js';
import {
  $, app, cpuThreads, currentMemoryMb, displayThreads, esc, fmtBytes, pushSample,
  type DispatchSummary,
} from './web_app_state.js';

export function drawChart(
  cv: HTMLCanvasElement | null,
  arr: number[],
  maxV: number,
  stroke: string,
  fill: string | null,
  grid: boolean,
  arr2?: number[],
  stroke2?: string,
): void {
  if (!cv) return;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 260;
  const h = cv.clientHeight || 110;
  if (cv.width !== Math.floor(w * dpr) || cv.height !== Math.floor(h * dpr)) {
    cv.width = Math.floor(w * dpr);
    cv.height = Math.floor(h * dpr);
  }
  const ctx = cv.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  if (grid) {
    ctx.strokeStyle = '#1f2630';
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const y = (h * i) / 4;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }
    for (let i = 1; i < 10; i++) {
      const x = (w * i) / 10;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
  }
  if (!arr.length) return;
  const mv = maxV > 0 ? maxV : 1;
  const plot = (a: number[], col: string, fl: string | null): void => {
    ctx.beginPath();
    for (let i = 0; i < a.length; i++) {
      const x = a.length === 1 ? w : (i / (a.length - 1)) * w;
      const v = Math.max(0, Math.min(mv, a[i]));
      const y = h - (v / mv) * (h - 4) - 2;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    if (fl) {
      ctx.lineTo(w, h); ctx.lineTo(0, h); ctx.closePath();
      ctx.fillStyle = fl; ctx.fill();
      ctx.beginPath();
      for (let i = 0; i < a.length; i++) {
        const x = a.length === 1 ? w : (i / (a.length - 1)) * w;
        const v = Math.max(0, Math.min(mv, a[i]));
        const y = h - (v / mv) * (h - 4) - 2;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
    }
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.8;
    ctx.stroke();
  };
  plot(arr, stroke, fill);
  if (arr2 && arr2.length && stroke2) plot(arr2, stroke2, null);
}

const lastOf = (a: number[]): number => (a.length ? a[a.length - 1] : 0);
export const statHtml = (kv: [string, string][]): string =>
  kv.map(([k, v]) => `<div class="stat"><div class="stat-k">${esc(k)}</div><div class="stat-v" title="${esc(v)}">${esc(v)}</div></div>`).join('');

let prevSg = '', prevSb = '', prevIo = '';
const setHtmlDiff = (el: HTMLElement | null, html: string, prev: string): string => {
  if (el && html !== prev) { el.innerHTML = html; return html; }
  return prev;
};

export function currentHybridSplit(): DispatchSummary {
  const n = app.liveDispatch?.nLayers ?? app.model?.cfg.nLayers ?? 0;
  const bk = (app.liveDispatch?.backend ?? ($<HTMLSelectElement>('r_bk').value as Backend));
  const activeEng = app.liveDispatch ? (app.liveDispatch.eng ?? null) : app.eng;
  const baseModel = app.silName ? app.silName.replace(/\.sil$/, '') : '';
  const modelPrefix = app.liveDispatch?.modelName && app.liveDispatch.modelName !== baseModel
    ? `${app.liveDispatch.modelName}: `
    : '';
  if (!n) return { backend: bk, cpuLayers: 0, gpuLayers: 0, npuLayers: 0, totalLayers: 0, label: '–', headerLabel: '–' };
  if (bk === 'webgpu') {
    const lbl = `${n}G+0C (webgpu)`;
    return { backend: bk, cpuLayers: 0, gpuLayers: n, npuLayers: 0, totalLayers: n, label: lbl, headerLabel: modelPrefix + lbl };
  }
  if (bk === 'wasm') {
    const lbl = `0G+${n}C (wasm)`;
    return { backend: bk, cpuLayers: n, gpuLayers: 0, npuLayers: 0, totalLayers: n, label: lbl, headerLabel: modelPrefix + lbl };
  }
  if (bk === 'webnn-cpu') {
    const lbl = `${n}C (webnn-cpu)`;
    return { backend: bk, cpuLayers: n, gpuLayers: 0, npuLayers: 0, totalLayers: n, label: lbl, headerLabel: modelPrefix + lbl };
  }
  if (bk === 'webnn-gpu') {
    const lbl = `${n}G (webnn-gpu)`;
    return { backend: bk, cpuLayers: 0, gpuLayers: n, npuLayers: 0, totalLayers: n, label: lbl, headerLabel: modelPrefix + lbl };
  }
  if (bk === 'webnn-npu') {
    const lbl = `${n}N (webnn-npu)`;
    return { backend: bk, cpuLayers: 0, gpuLayers: 0, npuLayers: n, totalLayers: n, label: lbl, headerLabel: modelPrefix + lbl };
  }
  const live = activeEng?.schedulerStats?.();
  if (app.liveDispatch) {
    const spSpec = app.liveDispatch.split;
    const s = live?.split
      ?? (typeof spSpec === 'number' ? spSpec : Array.isArray(spSpec) ? (spSpec[0] ?? Math.floor(n / 2)) : Math.floor(n / 2));
    const modeTag = spSpec === 'auto' || spSpec === undefined ? 'auto' : Array.isArray(spSpec) ? 'migrate' : 'fixed';
    const lbl = `${s}G+${n - s}C (${modeTag})`;
    return { backend: bk, cpuLayers: n - s, gpuLayers: s, npuLayers: 0, totalLayers: n, label: lbl, headerLabel: modelPrefix + lbl };
  }
  const auto = $<HTMLInputElement>('r_auto').checked;
  const s = auto ? (live?.split ?? Math.floor(n / 2)) : +$<HTMLInputElement>('r_split').value;
  const lbl = `${s}G+${n - s}C (${auto ? 'auto' : 'fixed'})`;
  return { backend: bk, cpuLayers: n - s, gpuLayers: s, npuLayers: 0, totalLayers: n, label: lbl, headerLabel: lbl };
}

export function drawLayers(): void {
  const uiBk = $<HTMLSelectElement>('r_bk').value as Backend;
  const auto = $<HTMLInputElement>('r_auto').checked;
  $('hybWrap').classList.toggle('hide', uiBk !== 'hybrid');
  $<HTMLInputElement>('r_split').disabled = auto;
  if (!app.model && !app.liveDispatch) {
    $('layerHdr').textContent = 'Layer Dispatch';
    $('layers').textContent = '';
    $('schedInfo').textContent = 'No model loaded.';
    return;
  }
  const sp = currentHybridSplit();
  const { backend: bk, gpuLayers, totalLayers, headerLabel } = sp;
  if (!app.liveDispatch) {
    $('r_splitv').textContent = auto ? `auto (${gpuLayers}/${totalLayers})` : `${gpuLayers}/${totalLayers}`;
  }
  $('layerHdr').textContent = `Layer Dispatch — ${headerLabel}`;
  const boxes: string[] = [];
  for (let l = 0; l < totalLayers; l++) {
    if (bk === 'webnn-cpu') {
      boxes.push(`<div class="lyr" style="background:#d2a8ff;color:#0d1117" title="Layer ${l}: WebNN CPU Graph">${l}</div>`);
    } else if (bk === 'webnn-gpu') {
      boxes.push(`<div class="lyr" style="background:#39d353;color:#0d1117" title="Layer ${l}: WebNN GPU Graph">${l}</div>`);
    } else if (bk === 'webnn-npu') {
      boxes.push(`<div class="lyr" style="background:#ffa657;color:#0d1117" title="Layer ${l}: WebNN NPU Graph">${l}</div>`);
    } else {
      const onGpu = l < gpuLayers;
      boxes.push(`<div class="lyr" style="background:${onGpu ? '#3fb950' : '#58a6ff'}" title="Layer ${l}: ${onGpu ? 'WebGPU' : 'WASM CPU'}">${l}</div>`);
    }
  }
  $('layers').innerHTML = boxes.join('');
  const activeEng = app.liveDispatch ? (app.liveDispatch.eng ?? null) : app.eng;
  const st = activeEng?.schedulerStats?.();
  if (bk === 'hybrid' && st) {
    $('schedInfo').textContent = `Load balancer (${st.mode}): split ${st.split}/${totalLayers} | switches=${st.switches} | ${st.model}`;
  } else if (isWebNnBackend(bk)) {
    const devUpper = bk.replace('webnn-', '').toUpperCase();
    $('schedInfo').textContent = activeEng
      ? `All ${totalLayers} transformer layers + lm_head compiled as WebNN (${devUpper}) MLGraphs.`
      : `Compiling ${totalLayers} transformer layers + lm_head as WebNN (${devUpper}) MLGraphs…`;
  } else {
    $('schedInfo').textContent = bk === 'webgpu'
      ? `All ${totalLayers} transformer layers + lm_head dispatched on WebGPU.`
      : `All ${totalLayers} transformer layers + lm_head running on freestanding WASM.`;
  }
}

export function renderProfileBars(prof: { tag: string; pos: number; res: ProfileResult } | null): string {
  if (!prof) return '<span class="sub">Click <b>Run Decode Profile</b> or <b>Bench</b> to measure per-kernel Emb / RMS / Wqkv / RoPE / Attn / Wo / FFN / W2 / LMH / Arg latency.</span>';
  const p = prof.res;
  const vals = DECODE_PROF_KEYS.map((k) => [k, p.byKind[k]?.ms ?? 0] as const);
  const mx = Math.max(1e-5, ...vals.map(([, v]) => v));
  const hdr = `<div class="sub" style="margin-bottom:3px">${esc(prof.tag)} @ pos=${prof.pos} (${esc(p.method)}, total ${fmtProfileMs(p.totalMs)} ms/tok)</div>`;
  const bars = vals.map(([k, ms]) => {
    const pct = p.totalMs > 0 ? (100 * ms / p.totalMs) : 0;
    const pctStr = pct > 0 && pct < 1 ? pct.toFixed(1) : pct.toFixed(0);
    const col = k === 'Attn' || k === 'RoPE' ? '#58a6ff' : k === 'FFN' || k === 'W2' ? '#3fb950' : k === 'LMH' ? '#f778ba' : '#a371f7';
    return `<div class="pbar"><div class="k">${k}</div><div class="t"><i style="width:${(100 * ms / mx).toFixed(1)}%;background:${col}"></i></div><div class="v">${fmtProfileMs(ms)}ms (${pctStr}%)</div></div>`;
  }).join('');
  return hdr + bars;
}

export function updateProfilePanel(): void {
  $('profBars').innerHTML = renderProfileBars(app.lastProfile);
}

export function renderIoHtml(): string {
  const parts: string[] = [];
  if (app.activeIo) {
    const io = app.activeIo;
    const pct = io.total > 0 ? Math.min(100, (100 * io.done) / io.total) : 50;
    const progTxt = io.total > 0
      ? `${fmtBytes(io.done)} / ${fmtBytes(io.total)} (${pct.toFixed(0)}%) | ${io.mbs.toFixed(1)} MB/s`
      : `${fmtBytes(io.done)} | ${io.mbs.toFixed(1)} MB/s`;
    parts.push(`<div><b>[${io.op}]</b> ${esc(io.name)} — <span style="color:#3fb950">${progTxt}</span></div>`);
    parts.push(`<div class="prog"><i style="width:${pct.toFixed(1)}%"></i></div>`);
  } else {
    parts.push('<div class="sub">Idle — no active network fetch or local file read.</div>');
  }
  if (app.ioHistory.length) {
    parts.push('<div style="margin-top:4px;color:#8b949e">' + app.ioHistory.slice(0, 4).map((h) =>
      `<div>[${h.op}] ${esc(h.name)} — ${fmtBytes(h.done)} @ ${h.mbs.toFixed(1)} MB/s (${h.ok ? 'OK' : 'ERR'})</div>`).join('') + '</div>');
  }
  return parts.join('');
}

export function ensureCoresGrid(): void {
  const cg = $('coresGrid');
  if (cg.children.length === displayThreads) return;
  const cells: string[] = [];
  for (let i = 0; i < displayThreads; i++) {
    const role = i === 0 ? ' [UI/Host]' : i === 1 ? ' [Worker]' : '';
    cells.push(
      `<div class="core-box" id="cb_${i}">` +
      `<div class="core-lbl"><span>Thread ${i}${role}</span><span id="cl_${i}">0%</span></div>` +
      `<div class="core-cv-wrap"><canvas class="core-cv" id="cc_${i}"></canvas></div>` +
      `</div>`,
    );
  }
  cg.innerHTML = cells.join('');
}

export function drawPerf(): void {
  const tDraw0 = performance.now();
  const h = app.hist;
  const cCur = lastOf(h.cpu);
  const cHostCur = lastOf(h.cpuHost);
  const mCur = lastOf(h.mem);
  const bwCur = lastOf(h.bw);
  const gCur = lastOf(h.gpu);
  const vCur = lastOf(h.vram);
  const npuCur = lastOf(h.npu);
  const npuMemCur = lastOf(h.npuMem);
  const nCur = lastOf(h.net);
  const mem = currentMemoryMb();
  const hasCpu = typeof WebAssembly === 'object' || Boolean(app.webnnCaps.cpu);
  const hasAnyGpu = app.hasGpu || Boolean(app.webnnCaps.gpu);
  const hasNpu = Boolean(app.webnnCaps.npu);
  const memCap = Math.max(64, Math.ceil(Math.max(mCur, ...h.mem, 32) * 1.3));
  const bwCap = Math.max(5, app.bwPeakGbps * 1.25);
  const tpsCap = Math.max(50, ...h.tps, app.lastDecodeTokS * 1.15);

  $('c_cpu').classList.toggle('off', !hasCpu);
  $('c_gpu').classList.toggle('off', !hasAnyGpu);
  $('c_npu').classList.toggle('off', !hasNpu);

  $('cs_cpu').textContent = hasCpu ? `${cCur.toFixed(1)}% (${cpuThreads}T)` : 'Unavailable';
  $('cs_mem').textContent = `${mCur.toFixed(0)} MB | ${bwCur.toFixed(2)} GB/s`;
  $('cs_gpu').textContent = hasAnyGpu ? `${gCur.toFixed(1)}% | ${vCur.toFixed(0)} MB` : 'Unavailable';
  $('cs_npu').textContent = hasNpu ? `${npuCur.toFixed(1)}% | ${npuMemCur.toFixed(0)} MB` : 'Unavailable';
  $('cs_net').textContent = `${nCur.toFixed(1)} MB/s${app.activeIo ? ' (1 act)' : ''}`;
  $('cs_eng').textContent = app.busy && app.curLiveTokS > 0
    ? `${app.curLiveTokS.toFixed(1)} tok/s`
    : (app.lastDecodeTokS > 0 ? `Idle (${app.lastDecodeTokS.toFixed(1)} last)` : 'Idle');

  drawChart($<HTMLCanvasElement>('sp_cpu'), h.cpu, 100, hasCpu ? '#58a6ff' : '#484f58', hasCpu ? 'rgba(88,166,255,0.2)' : null, false);
  drawChart($<HTMLCanvasElement>('sp_mem'), h.mem, memCap, '#a371f7', 'rgba(163,113,247,0.2)', false);
  drawChart($<HTMLCanvasElement>('sp_gpu'), h.gpu, 100, hasAnyGpu ? '#3fb950' : '#484f58', hasAnyGpu ? 'rgba(63,185,80,0.2)' : null, false);
  drawChart($<HTMLCanvasElement>('sp_npu'), h.npu, 100, hasNpu ? '#ffa657' : '#484f58', hasNpu ? 'rgba(255,166,87,0.22)' : null, false);
  drawChart($<HTMLCanvasElement>('sp_net'), h.net, Math.max(10, app.netPeakMbs * 1.2), '#d29922', 'rgba(210,153,34,0.2)', false);
  drawChart($<HTMLCanvasElement>('sp_eng'), h.tps, tpsCap, '#f778ba', 'rgba(247,120,186,0.2)', false);

  const mc = $<HTMLCanvasElement>('mainCv');
  const sp = currentHybridSplit();
  const showCpu = app.selMetric === 'cpu';
  const showNet = app.selMetric === 'net';
  $('coresGrid').classList.toggle('hide', !showCpu);
  $('detExtra').classList.toggle('hide', showCpu);
  $('layerSec').classList.toggle('hide', showNet);
  $('profSec').classList.toggle('hide', showNet);
  $('ioSec').classList.toggle('hide', !showNet);

  let stats: [string, string][] = [];
  if (app.selMetric === 'cpu') {
    const activeThreads = h.threads.filter((ta) => lastOf(ta) >= 2).length;
    $('dt_t').textContent = `CPU (${cpuThreads} Logical Threads)`;
    $('dt_s').textContent = `Active thread: ${cCur.toFixed(1)}% | Host total: ${cHostCur.toFixed(1)}% across ${cpuThreads} logical threads`;
    drawChart(mc, h.cpu, 100, '#58a6ff', 'rgba(88,166,255,0.2)', true, h.cpuHost, '#79c0ff');
    ensureCoresGrid();
    for (let i = 0; i < displayThreads; i++) {
      const ta = h.threads[i];
      const pct = lastOf(ta);
      const lbl = $(`cl_${i}`);
      if (lbl) lbl.textContent = `${pct.toFixed(0)}%`;
      $(`cb_${i}`)?.classList.toggle('act', pct >= 3);
      drawChart($<HTMLCanvasElement>(`cc_${i}`), ta, 100, i === 0 ? '#79c0ff' : i === 1 ? '#3fb950' : '#58a6ff', i === 1 ? 'rgba(63,185,80,0.18)' : 'rgba(88,166,255,0.16)', true);
    }
    stats = [
      ['Active Thread', `${cCur.toFixed(1)}%`],
      ['Host Aggregate', `${cHostCur.toFixed(1)}% (${activeThreads}/${cpuThreads}T)`],
      ['CPU Heap / Tensors', `${(mem.wasmMb + mem.webnnCpuMb).toFixed(1)} MB`],
      ['CPU Layers', sp.totalLayers ? `${sp.cpuLayers} / ${sp.totalLayers}` : '–'],
    ];
  } else if (app.selMetric === 'mem') {
    $('dt_t').textContent = 'Memory Footprint & Weight-Streaming Bandwidth';
    $('dt_s').textContent = `${mCur.toFixed(1)} MB allocated | ${bwCur.toFixed(2)} GB/s streamed (peak ${app.bwPeakGbps.toFixed(2)} GB/s)`;
    drawChart(mc, h.mem, memCap, '#a371f7', 'rgba(163,113,247,0.2)', true, h.bw.map((x) => (x / bwCap) * memCap), '#39d353');
    stats = [
      ['Device Alloc', `${mCur.toFixed(1)} MB`],
      ['CPU / GPU / NPU', `${(mem.wasmMb + mem.webnnCpuMb).toFixed(0)} / ${(mem.gpuMb + mem.webnnGpuMb).toFixed(0)} / ${mem.webnnNpuMb.toFixed(0)} MB`],
      ['Stream BW', `${bwCur.toFixed(2)} GB/s`],
      ['Peak BW', `${app.bwPeakGbps.toFixed(2)} GB/s`],
    ];
  } else if (app.selMetric === 'gpu') {
    const gpuTitle = app.hasGpu ? app.gpuLabel : (app.webnnCaps.gpu ? 'Hardware GPU' : 'Unavailable');
    $('dt_t').textContent = `GPU (${gpuTitle})`;
    $('dt_s').textContent = hasAnyGpu
      ? `Active compute: ${gCur.toFixed(1)}% | GPU buffers / tensors: ${vCur.toFixed(1)} MB`
      : 'GPU compute unavailable in this browser';
    drawChart(mc, h.gpu, 100, hasAnyGpu ? '#3fb950' : '#484f58', hasAnyGpu ? 'rgba(63,185,80,0.2)' : null, true);
    stats = [
      ['Active Compute', hasAnyGpu ? `${gCur.toFixed(1)}%` : 'OFF'],
      ['GPU Buffers', `${vCur.toFixed(1)} MB`],
      ['Timestamps', sp.backend === 'webnn-gpu' ? 'MLContext Queue' : (app.gpuInfo?.features.includes('timestamp-query') ? 'HW Query' : 'Wall-Clock')],
      ['GPU Layers', sp.totalLayers ? `${sp.gpuLayers} / ${sp.totalLayers}` : '–'],
    ];
  } else if (app.selMetric === 'npu') {
    const curQuant = app.liveDispatch?.quant ?? app.model?.cfg.quant ?? QUANT.T158;
    $('dt_t').textContent = hasNpu ? 'NPU (Neural Engine)' : 'NPU (Unavailable)';
    $('dt_s').textContent = hasNpu
      ? `Active NPU compute: ${npuCur.toFixed(1)}% | Compiled graph + KV tensors: ${npuMemCur.toFixed(1)} MB`
      : 'NPU compute unavailable in this browser';
    drawChart(mc, h.npu, 100, hasNpu ? '#ffa657' : '#484f58', hasNpu ? 'rgba(255,166,87,0.22)' : null, true);
    stats = [
      ['Active NPU', hasNpu ? `${npuCur.toFixed(1)}%` : 'OFF'],
      ['NPU Footprint', `${npuMemCur.toFixed(1)} MB`],
      ['Graph Precision', curQuant === QUANT.FP32 ? 'FP32 GEMM' : 'FP16 GEMM + FP32 KV'],
      ['NPU Layers', sp.totalLayers ? `${sp.npuLayers} / ${sp.totalLayers}` : '–'],
    ];
  } else if (app.selMetric === 'net') {
    $('dt_t').textContent = 'Network & Local Asset I/O';
    $('dt_s').textContent = `${nCur.toFixed(2)} MB/s | Session total: ${app.netTotalMb.toFixed(1)} MB`;
    drawChart(mc, h.net, Math.max(10, app.netPeakMbs * 1.2), '#d29922', 'rgba(210,153,34,0.2)', true);
    stats = [
      ['Throughput', `${nCur.toFixed(2)} MB/s`],
      ['Peak I/O', `${app.netPeakMbs.toFixed(2)} MB/s`],
      ['Total Loaded', `${app.netTotalMb.toFixed(1)} MB`],
      ['Active I/O', app.activeIo ? `${app.activeIo.op}: ${app.activeIo.name}` : 'None'],
    ];
  } else {
    $('dt_t').textContent = 'Shale Inference Throughput & Layer Dispatch';
    $('dt_s').textContent = `Job: ${app.activeJob} | ${app.statusText}`;
    drawChart(mc, h.tps, tpsCap, '#f778ba', 'rgba(247,120,186,0.2)', true);
    const activeEng = app.liveDispatch ? (app.liveDispatch.eng ?? null) : app.eng;
    const spPct = activeEng?.ffnSparsity?.() ?? 0;
    stats = [
      ['Decode', `${(app.busy && app.curLiveTokS > 0 ? app.curLiveTokS : app.lastDecodeTokS).toFixed(1)} tok/s`],
      ['Prefill', app.lastPrefillTokS > 0 ? `${app.lastPrefillTokS.toFixed(1)} tok/s` : '–'],
      ['Layer Dispatch', sp.label],
      ['FFN Sparsity', spPct > 0 ? `${spPct.toFixed(1)}%` : (app.model && (app.model.cfg.flags & FLAG.SILU) ? 'SwiGLU' : '0.0%')],
    ];
  }

  prevSg = setHtmlDiff($('statsGrid'), statHtml(stats), prevSg);
  const ioHtml = renderIoHtml();
  prevIo = setHtmlDiff($('ioActiveBox'), ioHtml, prevIo);
  $('tmIoList').innerHTML = ioHtml;

  const modelSummary = app.model
    ? `d=${app.model.cfg.dModel} L=${app.model.cfg.nLayers} ${QUANT_NAMES[app.model.cfg.quant]}`
    : 'None';
  const wnSummary = (['cpu', 'gpu', 'npu'] as const).filter((d) => Boolean(app.webnnCaps[d])).map((d) => d.toUpperCase());
  const sbHtml = `<div class="sys-h">Web Runtime Overview</div>` + [
    ['GPU', app.gpuLabel],
    ['WebNN', wnSummary.length ? wnSummary.join(' / ') : 'None'],
    ['Model', app.liveDispatch?.modelName ?? (app.silName ? `${app.silName.replace(/\.sil$/, '')}` : 'None')],
    ['Shape', modelSummary],
    ['Job', app.activeJob],
    ['Dispatch', sp.label],
    ['Engine', `${app.lastDecodeTokS.toFixed(1)} / ${app.lastPrefillTokS.toFixed(0)} tok/s`],
    ['Peak BW', `${app.bwPeakGbps.toFixed(2)} GB/s`],
  ].map(([k, v]) => `<div class="sys-r"><span class="sys-k">${esc(k)}</span><span class="sys-v" title="${esc(v)}">${esc(v)}</span></div>`).join('');
  prevSb = setHtmlDiff($('sysBox'), sbHtml, prevSb);

  const npuStat = hasNpu ? ` NPU:${npuCur.toFixed(0)}%` : '';
  $('st').textContent =
    `Job: ${app.activeJob} | ${app.statusText} | CPU:${cCur.toFixed(0)}% GPU:${gCur.toFixed(0)}%${npuStat} RAM:${mCur.toFixed(0)}MB | ${(app.busy && app.curLiveTokS > 0 ? app.curLiveTokS : app.lastDecodeTokS).toFixed(1)} tok/s`;
  app.accThreadMs[0] += Math.min(8, performance.now() - tDraw0);
}

export function perfTick(): void {
  const now = performance.now();
  const dt = Math.max(50, now - app.lastTickMs);
  app.lastTickMs = now;
  let maxThreadPct = 0;
  let sumThreadPct = 0;
  for (let i = 0; i < displayThreads; i++) {
    const pct = Math.min(100, (app.accThreadMs[i] / dt) * 100);
    app.accThreadMs[i] = 0;
    pushSample(app.hist.threads[i], pct);
    if (pct > maxThreadPct) maxThreadPct = pct;
    sumThreadPct += pct;
  }
  const cpuPct = Math.max(maxThreadPct, Math.min(100, (app.accCpuMs / dt) * 100));
  const cpuHostPct = Math.min(100, sumThreadPct / Math.max(1, cpuThreads));
  const gpuPct = (app.hasGpu || Boolean(app.webnnCaps.gpu)) ? Math.min(100, (app.accGpuMs / dt) * 100) : 0;
  const npuPct = app.webnnCaps.npu ? Math.min(100, (app.accNpuMs / dt) * 100) : 0;
  const bwGbps = (app.accMemBytes / 1e9) / (dt / 1000);
  const netMbs = (app.accNetBytes / 1048576) / (dt / 1000);
  if (bwGbps > app.bwPeakGbps) app.bwPeakGbps = bwGbps;
  if (netMbs > app.netPeakMbs) app.netPeakMbs = netMbs;
  app.netTotalMb += app.accNetBytes / 1048576;
  app.accCpuMs = 0; app.accGpuMs = 0; app.accNpuMs = 0; app.accMemBytes = 0; app.accNetBytes = 0;

  const mem = currentMemoryMb();
  pushSample(app.hist.cpu, cpuPct);
  pushSample(app.hist.cpuHost, cpuHostPct);
  pushSample(app.hist.mem, mem.totalMb);
  pushSample(app.hist.bw, bwGbps);
  pushSample(app.hist.gpu, gpuPct);
  pushSample(app.hist.vram, mem.gpuMb + mem.webnnGpuMb);
  pushSample(app.hist.npu, npuPct);
  pushSample(app.hist.npuMem, mem.webnnNpuMb);
  pushSample(app.hist.net, netMbs);
  pushSample(app.hist.tps, app.busy ? app.curLiveTokS : 0);

  drawLayers();
  drawPerf();
}
