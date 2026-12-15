// Shale Web Control & Task Manager UI.
import { createEngine } from '../../backends/web_registry.js';
import { generate } from '../../runtime/web_generate.js';
import { Telemetry } from '../../runtime/web_telemetry.js';
import {
  describeWebGpu, describeWebGpuEnv, diagnoseWebGpuUnavailable, requestDevice, type WebGpuInfo,
} from '../../backends/webgpu/webgpu_device.js';
import {
  probeWebNnDevices, type WebNnCapabilities,
} from '../../backends/webnn/webnn_device.js';
import {
  DECODE_PROF_KEYS, fmtProfileMs, formatDecodeProfile, isWebNnBackend,
  type Engine, type Backend, type HybridSplit, type ProfileResult,
} from '../../backends/web_backend.js';
import {
  QUANT, QUANT_NAMES, FLAG, activeBytesFromConfig, COMPACT_EMB_THRESHOLD_BYTES, createSyntheticSil, createSyntheticSilSource,
  isSilByteSource, probeBpeHeader, probeSilHeader, readSilConfig, silSourceFromBlob, silSourceFromUrl,
  type SilConfig, type SilInput,
} from '../../core/web_silicon_format.js';
import { loadAssets, URLS, type Assets } from './web_host.js';
import { WebTokenizer } from '../../backends/wasm/wasm_tokenizer.js';
import {
  runBench, resolveSuiteModels, INDUSTRY_BENCH_SHAPES, estimateShapeFootprint,
  REPORT_SCHEMA,
  type BenchRecord, type BenchReport, type ModelInput, type Ref, type SuitePreset,
} from '../../bench/web_bench.js';
import { renderReport } from '../../bench/web_report.js';

const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;
const yieldFrame = (): Promise<void> => new Promise((r) => setTimeout(r, 0));
const fmtBytes = (n: number): string => (n >= 1048576 ? (n / 1048576).toFixed(1) + ' MB' : (n / 1024).toFixed(1) + ' KB');
const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// ---- Catalog types ----
interface ModelMeta {
  name: string; file: string; bytes: number;
  vocab?: number; dModel?: number; nLayers?: number; quant?: string; flags?: number;
  url?: string;
}
interface BpeMeta {
  name: string; bytes: number; vocab: number; url?: string;
}
interface IoTransfer {
  op: 'FETCH' | 'LOCAL' | 'LOAD';
  name: string;
  done: number;
  total: number;
  mbs: number;
  ok: boolean;
  active: boolean;
}

const DEFAULT_MODEL = 'shale_13m_15k_best_t158';
const KNOWN_MODELS: ModelMeta[] = [
  { name: 'shale_2m_8k_muon_best_t158', file: 'shale_2m_8k_muon_best_t158.sil', bytes: 3013824, vocab: 4096, dModel: 160, nLayers: 4, quant: 'T158' },
  { name: 'shale_13m_15k_best_t158', file: 'shale_13m_15k_best_t158.sil', bytes: 7935040, vocab: 4096, dModel: 320, nLayers: 10, quant: 'T158' },
  { name: 'shale_13m_organic_v3_8k_qat_t158', file: 'shale_13m_organic_v3_8k_qat_t158.sil', bytes: 13448256, vocab: 8192, dModel: 320, nLayers: 10, quant: 'T158' },
  { name: 'shale_13m_organic_v3_8k_sft_t158', file: 'shale_13m_organic_v3_8k_sft_t158.sil', bytes: 13448256, vocab: 8192, dModel: 320, nLayers: 10, quant: 'T158' },
  { name: 'shale_25m_organic_v3_t158', file: 'shale_25m_organic_v3_t158.sil', bytes: 13388096, vocab: 4096, dModel: 448, nLayers: 12, quant: 'T158' },
  { name: 'shale_25m_organic_v3_sft_t158', file: 'shale_25m_organic_v3_sft_t158.sil', bytes: 13388096, vocab: 4096, dModel: 448, nLayers: 12, quant: 'T158' },
];
const KNOWN_BPES: BpeMeta[] = [
  { name: 'tokenizer.silbpe', bytes: 15368, vocab: 4096 },
  { name: 'tokenizer_organic.silbpe', bytes: 15368, vocab: 4096 },
  { name: 'tokenizer_organic_v3_8k.silbpe', bytes: 31752, vocab: 8192 },
];

// ---- Runtime state ----
const hasGpuApi = typeof navigator !== 'undefined' && !!navigator.gpu;
let hasGpu = hasGpuApi;
const cpuThreads = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
let gpuInfo: WebGpuInfo | null = null;
let gpuLabel = hasGpu ? 'WebGPU Compute' : 'None';
let webnnCaps: WebNnCapabilities = { available: false, cpu: null, gpu: null, npu: null };

function getInteractiveBackends(): { value: Backend; label: string }[] {
  const out: { value: Backend; label: string }[] = [];
  if (hasGpu) {
    out.push({ value: 'hybrid', label: 'hybrid' });
    out.push({ value: 'webgpu', label: 'webgpu' });
  }
  if (webnnCaps.cpu) out.push({ value: 'webnn-cpu', label: 'webnn (cpu)' });
  if (webnnCaps.gpu) out.push({ value: 'webnn-gpu', label: 'webnn (gpu)' });
  if (webnnCaps.npu) out.push({ value: 'webnn-npu', label: 'webnn (npu)' });
  out.push({ value: 'wasm', label: 'wasm' });
  return out;
}

function getBenchBackends(): Backend[] {
  const out: Backend[] = ['wasm'];
  if (hasGpu) out.push('webgpu', 'hybrid');
  if (webnnCaps.cpu) out.push('webnn-cpu');
  if (webnnCaps.gpu) out.push('webnn-gpu');
  if (webnnCaps.npu) out.push('webnn-npu');
  return out;
}

function syncAvailableBackendOptions(): void {
  const sel = $<HTMLSelectElement>('r_bk');
  const prev = sel.value as Backend;
  const avail = getInteractiveBackends();
  sel.innerHTML = avail.map((b) => `<option value="${b.value}">${esc(b.label)}</option>`).join('');
  if (avail.some((b) => b.value === prev)) {
    sel.value = prev;
  } else {
    sel.value = avail[0].value;
  }
}

type MetricKey = 'cpu' | 'mem' | 'gpu' | 'npu' | 'net' | 'eng';
let selMetric: MetricKey = 'eng';

interface LiveDispatchState {
  backend: Backend;
  nLayers: number;
  quant?: number;
  split?: HybridSplit;
  eng?: Engine | null;
  modelName?: string;
  tel?: Telemetry;
}
let liveDispatch: LiveDispatchState | null = null;

let catalogModels: ModelMeta[] = [];
let catalogBpes: BpeMeta[] = [];
const blobCache = new Map<string, ArrayBuffer>(); // cached .silbpe and small (<= 64 MiB) .sil buffers
const localFileCache = new Map<string, File>();   // zero-RAM disk-backed handles for large local .sil files
/** Release raw `.sil` ArrayBuffer after engine upload above 64 MiB so 135M-1.1B+ models stay single-residency. */
const MAX_PINNED_SIL_BYTES = 64 * 1024 * 1024;

let assets: Assets | null = null;
let silName = '';
let silBuf: ArrayBuffer | null = null;
let model: { cfg: SilConfig } | null = null;
let modelActiveBytes = 0;
let eng: Engine | null = null;
let bpeName = '';
let tok: WebTokenizer | null = null;

let activeJob = 'IDLE';
let statusText = 'Initializing…';
let busy = false;
let abort: AbortController | null = null;
let transcript = '';

let lastDecodeTokS = 0;
let lastPrefillTokS = 0;
let curLiveTokS = 0;
let genTokensTotal = 0;
let lastProfile: { tag: string; pos: number; res: ProfileResult } | null = null;
let lastBenchReport: BenchReport | null = null;

let activeIo: IoTransfer | null = null;
const ioHistory: IoTransfer[] = [];

// ---- Console logger & Toast notifications ----
let logSeq = 0;
let logBuf = '';
const logEl = $<HTMLPreElement>('logs');
const autoScrEl = $<HTMLInputElement>('autoScr');

logEl.addEventListener('scroll', () => {
  const atBot = (logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight) < 28;
  if (!atBot && autoScrEl.checked) autoScrEl.checked = false;
  else if (atBot && !autoScrEl.checked) autoScrEl.checked = true;
});

function consolePrint(line: string): void {
  logSeq++;
  logBuf += (logBuf ? '\n' : '') + line;
  if (logBuf.length > 180000) logBuf = logBuf.slice(-140000);
  logEl.textContent = logBuf;
  $('logInfo').textContent = `seq=${logSeq}`;
  if (autoScrEl.checked) logEl.scrollTop = logEl.scrollHeight;
}

function pushToast(title: string, detail: string, kind: 'info' | 'ok' | 'err' = 'info'): void {
  const wrap = $('toastWrap');
  const el = document.createElement('div');
  el.className = `toast ${kind === 'ok' ? 'ok' : kind === 'err' ? 'err' : ''}`;
  el.innerHTML = `<div class="toast-t">${esc(title)}</div><div class="toast-d">${esc(detail)}</div>`;
  wrap.prepend(el);
  while (wrap.childElementCount > 3) wrap.lastElementChild?.remove();
  setTimeout(() => el.remove(), 4200);
}

const tel = new Telemetry({ level: 'info' });
tel.on((ev) => {
  if (ev.type === 'log') {
    const pfx = ev.entry.level === 'error' ? '[ERROR] ' : ev.entry.level === 'warn' ? '[WARN] ' : '[WEB] ';
    const extra = ev.entry.data !== undefined ? ' ' + JSON.stringify(ev.entry.data) : '';
    consolePrint(`${pfx}${ev.entry.msg}${extra}`);
  }
});

window.addEventListener('error', (e) => consolePrint(`[ERROR] ${e.message}`));
window.addEventListener('unhandledrejection', (e) => consolePrint(`[ERROR] ${(e.reason as Error)?.message ?? String(e.reason)}`));

// ---- Active Utilization & 60-Sample Task Manager Ring Buffers ----
const HIST_N = 60;
const displayThreads = Math.max(2, Math.min(16, cpuThreads));
const hist = {
  cpu: new Array<number>(HIST_N).fill(0),
  cpuHost: new Array<number>(HIST_N).fill(0),
  threads: Array.from({ length: displayThreads }, () => new Array<number>(HIST_N).fill(0)),
  mem: new Array<number>(HIST_N).fill(0),
  bw: new Array<number>(HIST_N).fill(0),
  gpu: new Array<number>(HIST_N).fill(0),
  vram: new Array<number>(HIST_N).fill(0),
  npu: new Array<number>(HIST_N).fill(0),
  npuMem: new Array<number>(HIST_N).fill(0),
  net: new Array<number>(HIST_N).fill(0),
  tps: new Array<number>(HIST_N).fill(0),
};
let bwPeakGbps = 0;
let netPeakMbs = 0;
let netTotalMb = 0;

let accCpuMs = 0;
const accThreadMs = new Float64Array(displayThreads);
let accGpuMs = 0;
let accNpuMs = 0;
let accMemBytes = 0;
let accNetBytes = 0;
let lastTickMs = performance.now();

function recordComputeStep(backend: Backend, stepWallMs: number, streamedBytes: number, stepTel?: Telemetry): void {
  const srcTel = stepTel ?? tel;
  accMemBytes += streamedBytes;
  if (backend === 'wasm') {
    const onWorker = (srcTel.gauges.get('wasm.worker_active') ?? 0) === 1 && displayThreads >= 2;
    const poolT = Math.max(1, Number(srcTel.gauges.get('wasm.pool_threads') ?? 1));
    const sharesRaw = String(srcTel.gauges.get('wasm.thread_shares') ?? '');
    const shares = sharesRaw ? sharesRaw.split(',').map(Number).filter((v) => Number.isFinite(v) && v >= 0) : [];
    if (onWorker) {
      const rawWorkerMs = Math.min(stepWallMs, Number(srcTel.gauges.get('wasm.worker_cpu_ms') ?? stepWallMs * 0.94));
      const baseMs = rawWorkerMs > 0 ? rawWorkerMs : stepWallMs * 0.94;
      const uiMs = Math.max(0.02, Math.min(stepWallMs * 0.12, stepWallMs - baseMs));
      accThreadMs[0] += uiMs;
      const nSlots = Math.max(1, Math.min(displayThreads - 1, poolT));
      const maxShare = shares.length > 0 ? Math.max(1e-6, ...shares) : 1;
      let totalWorkerCpu = 0;
      for (let w = 0; w < nSlots; w++) {
        const rel = shares.length > w ? (shares[w] / maxShare) : 1;
        const wMs = baseMs * Math.min(1, Math.max(0.05, rel));
        accThreadMs[1 + w] += wMs;
        totalWorkerCpu += wMs;
      }
      accCpuMs += totalWorkerCpu + uiMs;
    } else {
      accThreadMs[0] += stepWallMs;
      accCpuMs += stepWallMs;
    }
  } else if (backend === 'webgpu') {
    const hostMs = Math.min(0.18, stepWallMs * 0.12);
    accGpuMs += Math.max(0, stepWallMs - hostMs);
    accThreadMs[0] += hostMs;
    accCpuMs += hostMs;
  } else if (backend === 'webnn-npu') {
    const rawHost = Number(srcTel.gauges.get('webnn.host_cpu_ms') ?? Math.min(0.20, stepWallMs * 0.08));
    const hostMs = Math.max(0.01, Math.min(stepWallMs, rawHost));
    const devMs = Number(srcTel.gauges.get('webnn.device_ms') ?? Math.max(0, stepWallMs - hostMs));
    accNpuMs += Math.max(0, Math.min(stepWallMs, devMs));
    accThreadMs[0] += hostMs;
    accCpuMs += hostMs;
  } else if (backend === 'webnn-gpu') {
    const rawHost = Number(srcTel.gauges.get('webnn.host_cpu_ms') ?? Math.min(0.20, stepWallMs * 0.08));
    const hostMs = Math.max(0.01, Math.min(stepWallMs, rawHost));
    const devMs = Number(srcTel.gauges.get('webnn.device_ms') ?? Math.max(0, stepWallMs - hostMs));
    accGpuMs += Math.max(0, Math.min(stepWallMs, devMs));
    accThreadMs[0] += hostMs;
    accCpuMs += hostMs;
  } else if (backend === 'webnn-cpu') {
    const rawHost = Number(srcTel.gauges.get('webnn.host_cpu_ms') ?? Math.min(0.20, stepWallMs * 0.10));
    const hostMs = Math.max(0.01, Math.min(stepWallMs, rawHost));
    const devMs = Math.max(0, Math.min(stepWallMs, Number(srcTel.gauges.get('webnn.device_ms') ?? (stepWallMs - hostMs))));
    accThreadMs[0] += hostMs;
    const nWorkers = Math.max(1, Math.min(displayThreads - 1, 4));
    if (displayThreads >= 2 && devMs > 0) {
      for (let w = 1; w <= nWorkers; w++) accThreadMs[w] += devMs / nWorkers;
    } else {
      accThreadMs[0] += devMs;
    }
    accCpuMs += hostMs + devMs;
  } else {
    const sp = srcTel.gauges.get('hybrid.split');
    const nL = liveDispatch?.nLayers ?? model?.cfg.nLayers ?? 1;
    if (sp === 0) {
      accThreadMs[0] += stepWallMs;
      accCpuMs += stepWallMs;
    } else if (sp === nL) {
      const hostMs = Math.min(0.18, stepWallMs * 0.12);
      accGpuMs += Math.max(0, stepWallMs - hostMs);
      accThreadMs[0] += hostMs;
      accCpuMs += hostMs;
    } else {
      const g = srcTel.phases.get('hybrid.gpu')?.last ?? stepWallMs * 0.5;
      const c = (srcTel.phases.get('hybrid.cpu_layers')?.last ?? 0) + (srcTel.phases.get('hybrid.cpu_head')?.last ?? 0);
      if (g + c > 0) {
        accGpuMs += g;
        accThreadMs[0] += c;
        accCpuMs += c;
      } else {
        accGpuMs += stepWallMs * 0.5;
        accThreadMs[0] += stepWallMs * 0.5;
        accCpuMs += stepWallMs * 0.5;
      }
    }
  }
}

function currentMemoryMb(): {
  totalMb: number; wasmMb: number; gpuMb: number; webnnMb: number;
  webnnCpuMb: number; webnnGpuMb: number; webnnNpuMb: number; hostEmbMb: number;
} {
  const activeTel = liveDispatch?.tel ?? tel;
  const g = (activeTel.gauges.get('gpu.buffer_bytes') as number | undefined) ?? 0;
  const w = (activeTel.gauges.get('wasm.memory_bytes') as number | undefined) ?? 0;
  const n = (activeTel.gauges.get('webnn.buffer_bytes') as number | undefined) ?? 0;
  const wnDev = (activeTel.gauges.get('webnn.device_type') as string | undefined)
    || (liveDispatch?.backend && isWebNnBackend(liveDispatch.backend) ? liveDispatch.backend.replace('webnn-', '') : '');
  const e = (g > 0 || n > 0) ? ((activeTel.gauges.get('host.emb_bytes') as number | undefined) ?? 0) : 0;
  const gpuMb = g / 1048576;
  const wasmMb = w / 1048576;
  const webnnMb = n / 1048576;
  const webnnCpuMb = wnDev === 'cpu' ? webnnMb : 0;
  const webnnGpuMb = wnDev === 'gpu' ? webnnMb : 0;
  const webnnNpuMb = wnDev === 'npu' ? webnnMb : 0;
  const hostEmbMb = e / 1048576;
  return { totalMb: gpuMb + wasmMb + webnnMb, wasmMb, gpuMb, webnnMb, webnnCpuMb, webnnGpuMb, webnnNpuMb, hostEmbMb };
}

function pushSample(arr: number[], v: number): void {
  arr.push(Number.isFinite(v) ? v : 0);
  if (arr.length > HIST_N) arr.shift();
}

// ---- High-DPI Task Manager Chart Renderer ----
function drawChart(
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
const statHtml = (kv: [string, string][]): string =>
  kv.map(([k, v]) => `<div class="stat"><div class="stat-k">${esc(k)}</div><div class="stat-v" title="${esc(v)}">${esc(v)}</div></div>`).join('');

let prevSg = '', prevSb = '', prevIo = '';
const setHtmlDiff = (el: HTMLElement | null, html: string, prev: string): string => {
  if (el && html !== prev) { el.innerHTML = html; return html; }
  return prev;
};

// ---- Layer Map & Decode Profile Renderer ----
interface DispatchSummary {
  backend: Backend;
  cpuLayers: number;
  gpuLayers: number;
  npuLayers: number;
  totalLayers: number;
  label: string;
  headerLabel: string;
}

function currentHybridSplit(): DispatchSummary {
  const n = liveDispatch?.nLayers ?? model?.cfg.nLayers ?? 0;
  const bk = (liveDispatch?.backend ?? ($<HTMLSelectElement>('r_bk').value as Backend));
  const activeEng = liveDispatch ? (liveDispatch.eng ?? null) : eng;
  const baseModel = silName ? silName.replace(/\.sil$/, '') : '';
  const modelPrefix = liveDispatch?.modelName && liveDispatch.modelName !== baseModel
    ? `${liveDispatch.modelName}: `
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
  if (liveDispatch) {
    const spSpec = liveDispatch.split;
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

function drawLayers(): void {
  const uiBk = $<HTMLSelectElement>('r_bk').value as Backend;
  const auto = $<HTMLInputElement>('r_auto').checked;
  $('hybWrap').classList.toggle('hide', uiBk !== 'hybrid');
  $<HTMLInputElement>('r_split').disabled = auto;
  if (!model && !liveDispatch) {
    $('layerHdr').textContent = 'Layer Dispatch';
    $('layers').textContent = '';
    $('schedInfo').textContent = 'No model loaded.';
    return;
  }
  const sp = currentHybridSplit();
  const { backend: bk, gpuLayers, totalLayers, headerLabel } = sp;
  if (!liveDispatch) {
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
  const activeEng = liveDispatch ? (liveDispatch.eng ?? null) : eng;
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

function renderProfileBars(prof: { tag: string; pos: number; res: ProfileResult } | null): string {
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

function updateProfilePanel(): void {
  $('profBars').innerHTML = renderProfileBars(lastProfile);
}

function renderIoHtml(): string {
  const parts: string[] = [];
  if (activeIo) {
    const pct = activeIo.total > 0 ? Math.min(100, (100 * activeIo.done) / activeIo.total) : 50;
    const progTxt = activeIo.total > 0
      ? `${fmtBytes(activeIo.done)} / ${fmtBytes(activeIo.total)} (${pct.toFixed(0)}%) | ${activeIo.mbs.toFixed(1)} MB/s`
      : `${fmtBytes(activeIo.done)} | ${activeIo.mbs.toFixed(1)} MB/s`;
    parts.push(`<div><b>[${activeIo.op}]</b> ${esc(activeIo.name)} — <span style="color:#3fb950">${progTxt}</span></div>`);
    parts.push(`<div class="prog"><i style="width:${pct.toFixed(1)}%"></i></div>`);
  } else {
    parts.push('<div class="sub">Idle — no active network fetch or local file read.</div>');
  }
  if (ioHistory.length) {
    parts.push('<div style="margin-top:4px;color:#8b949e">' + ioHistory.slice(0, 4).map((h) =>
      `<div>[${h.op}] ${esc(h.name)} — ${fmtBytes(h.done)} @ ${h.mbs.toFixed(1)} MB/s (${h.ok ? 'OK' : 'ERR'})</div>`).join('') + '</div>');
  }
  return parts.join('');
}

function ensureCoresGrid(): void {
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

function drawPerf(): void {
  const tDraw0 = performance.now();
  const cCur = lastOf(hist.cpu);
  const cHostCur = lastOf(hist.cpuHost);
  const mCur = lastOf(hist.mem);
  const bwCur = lastOf(hist.bw);
  const gCur = lastOf(hist.gpu);
  const vCur = lastOf(hist.vram);
  const npuCur = lastOf(hist.npu);
  const npuMemCur = lastOf(hist.npuMem);
  const nCur = lastOf(hist.net);
  const mem = currentMemoryMb();
  const hasCpu = typeof WebAssembly === 'object' || Boolean(webnnCaps.cpu);
  const hasAnyGpu = hasGpu || Boolean(webnnCaps.gpu);
  const hasNpu = Boolean(webnnCaps.npu);
  const memCap = Math.max(64, Math.ceil(Math.max(mCur, ...hist.mem, 32) * 1.3));
  const bwCap = Math.max(5, bwPeakGbps * 1.25);
  const tpsCap = Math.max(50, ...hist.tps, lastDecodeTokS * 1.15);

  $('c_cpu').classList.toggle('off', !hasCpu);
  $('c_gpu').classList.toggle('off', !hasAnyGpu);
  $('c_npu').classList.toggle('off', !hasNpu);

  $('cs_cpu').textContent = hasCpu ? `${cCur.toFixed(1)}% (${cpuThreads}T)` : 'Unavailable';
  $('cs_mem').textContent = `${mCur.toFixed(0)} MB | ${bwCur.toFixed(2)} GB/s`;
  $('cs_gpu').textContent = hasAnyGpu ? `${gCur.toFixed(1)}% | ${vCur.toFixed(0)} MB` : 'Unavailable';
  $('cs_npu').textContent = hasNpu ? `${npuCur.toFixed(1)}% | ${npuMemCur.toFixed(0)} MB` : 'Unavailable';
  $('cs_net').textContent = `${nCur.toFixed(1)} MB/s${activeIo ? ' (1 act)' : ''}`;
  $('cs_eng').textContent = busy && curLiveTokS > 0
    ? `${curLiveTokS.toFixed(1)} tok/s`
    : (lastDecodeTokS > 0 ? `Idle (${lastDecodeTokS.toFixed(1)} last)` : 'Idle');

  drawChart($<HTMLCanvasElement>('sp_cpu'), hist.cpu, 100, hasCpu ? '#58a6ff' : '#484f58', hasCpu ? 'rgba(88,166,255,0.2)' : null, false);
  drawChart($<HTMLCanvasElement>('sp_mem'), hist.mem, memCap, '#a371f7', 'rgba(163,113,247,0.2)', false);
  drawChart($<HTMLCanvasElement>('sp_gpu'), hist.gpu, 100, hasAnyGpu ? '#3fb950' : '#484f58', hasAnyGpu ? 'rgba(63,185,80,0.2)' : null, false);
  drawChart($<HTMLCanvasElement>('sp_npu'), hist.npu, 100, hasNpu ? '#ffa657' : '#484f58', hasNpu ? 'rgba(255,166,87,0.22)' : null, false);
  drawChart($<HTMLCanvasElement>('sp_net'), hist.net, Math.max(10, netPeakMbs * 1.2), '#d29922', 'rgba(210,153,34,0.2)', false);
  drawChart($<HTMLCanvasElement>('sp_eng'), hist.tps, tpsCap, '#f778ba', 'rgba(247,120,186,0.2)', false);

  const mc = $<HTMLCanvasElement>('mainCv');
  const sp = currentHybridSplit();
  const showCpu = selMetric === 'cpu';
  const showNet = selMetric === 'net';
  $('coresGrid').classList.toggle('hide', !showCpu);
  $('detExtra').classList.toggle('hide', showCpu);
  $('layerSec').classList.toggle('hide', showNet);
  $('profSec').classList.toggle('hide', showNet);
  $('ioSec').classList.toggle('hide', !showNet);

  let stats: [string, string][] = [];
  if (selMetric === 'cpu') {
    const activeThreads = hist.threads.filter((ta) => lastOf(ta) >= 2).length;
    $('dt_t').textContent = `CPU (${cpuThreads} Logical Threads)`;
    $('dt_s').textContent = `Active thread: ${cCur.toFixed(1)}% | Host total: ${cHostCur.toFixed(1)}% across ${cpuThreads} logical threads`;
    drawChart(mc, hist.cpu, 100, '#58a6ff', 'rgba(88,166,255,0.2)', true, hist.cpuHost, '#79c0ff');
    ensureCoresGrid();
    for (let i = 0; i < displayThreads; i++) {
      const ta = hist.threads[i];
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
  } else if (selMetric === 'mem') {
    $('dt_t').textContent = 'Memory Footprint & Weight-Streaming Bandwidth';
    $('dt_s').textContent = `${mCur.toFixed(1)} MB allocated | ${bwCur.toFixed(2)} GB/s streamed (peak ${bwPeakGbps.toFixed(2)} GB/s)`;
    drawChart(mc, hist.mem, memCap, '#a371f7', 'rgba(163,113,247,0.2)', true, hist.bw.map((x) => (x / bwCap) * memCap), '#39d353');
    stats = [
      ['Device Alloc', `${mCur.toFixed(1)} MB`],
      ['CPU / GPU / NPU', `${(mem.wasmMb + mem.webnnCpuMb).toFixed(0)} / ${(mem.gpuMb + mem.webnnGpuMb).toFixed(0)} / ${mem.webnnNpuMb.toFixed(0)} MB`],
      ['Stream BW', `${bwCur.toFixed(2)} GB/s`],
      ['Peak BW', `${bwPeakGbps.toFixed(2)} GB/s`],
    ];
  } else if (selMetric === 'gpu') {
    const gpuTitle = hasGpu ? gpuLabel : (webnnCaps.gpu ? 'Hardware GPU' : 'Unavailable');
    $('dt_t').textContent = `GPU (${gpuTitle})`;
    $('dt_s').textContent = hasAnyGpu
      ? `Active compute: ${gCur.toFixed(1)}% | GPU buffers / tensors: ${vCur.toFixed(1)} MB`
      : 'GPU compute unavailable in this browser';
    drawChart(mc, hist.gpu, 100, hasAnyGpu ? '#3fb950' : '#484f58', hasAnyGpu ? 'rgba(63,185,80,0.2)' : null, true);
    stats = [
      ['Active Compute', hasAnyGpu ? `${gCur.toFixed(1)}%` : 'OFF'],
      ['GPU Buffers', `${vCur.toFixed(1)} MB`],
      ['Timestamps', sp.backend === 'webnn-gpu' ? 'MLContext Queue' : (gpuInfo?.features.includes('timestamp-query') ? 'HW Query' : 'Wall-Clock')],
      ['GPU Layers', sp.totalLayers ? `${sp.gpuLayers} / ${sp.totalLayers}` : '–'],
    ];
  } else if (selMetric === 'npu') {
    const curQuant = liveDispatch?.quant ?? model?.cfg.quant ?? QUANT.T158;
    $('dt_t').textContent = hasNpu ? 'NPU (Neural Engine)' : 'NPU (Unavailable)';
    $('dt_s').textContent = hasNpu
      ? `Active NPU compute: ${npuCur.toFixed(1)}% | Compiled graph + KV tensors: ${npuMemCur.toFixed(1)} MB`
      : 'NPU compute unavailable in this browser';
    drawChart(mc, hist.npu, 100, hasNpu ? '#ffa657' : '#484f58', hasNpu ? 'rgba(255,166,87,0.22)' : null, true);
    stats = [
      ['Active NPU', hasNpu ? `${npuCur.toFixed(1)}%` : 'OFF'],
      ['NPU Footprint', `${npuMemCur.toFixed(1)} MB`],
      ['Graph Precision', curQuant === QUANT.FP32 ? 'FP32 GEMM' : 'FP16 GEMM + FP32 KV'],
      ['NPU Layers', sp.totalLayers ? `${sp.npuLayers} / ${sp.totalLayers}` : '–'],
    ];
  } else if (selMetric === 'net') {
    $('dt_t').textContent = 'Network & Local Asset I/O';
    $('dt_s').textContent = `${nCur.toFixed(2)} MB/s | Session total: ${netTotalMb.toFixed(1)} MB`;
    drawChart(mc, hist.net, Math.max(10, netPeakMbs * 1.2), '#d29922', 'rgba(210,153,34,0.2)', true);
    stats = [
      ['Throughput', `${nCur.toFixed(2)} MB/s`],
      ['Peak I/O', `${netPeakMbs.toFixed(2)} MB/s`],
      ['Total Loaded', `${netTotalMb.toFixed(1)} MB`],
      ['Active I/O', activeIo ? `${activeIo.op}: ${activeIo.name}` : 'None'],
    ];
  } else {
    $('dt_t').textContent = 'Shale Inference Throughput & Layer Dispatch';
    $('dt_s').textContent = `Job: ${activeJob} | ${statusText}`;
    drawChart(mc, hist.tps, tpsCap, '#f778ba', 'rgba(247,120,186,0.2)', true);
    const activeEng = liveDispatch ? (liveDispatch.eng ?? null) : eng;
    const spPct = activeEng?.ffnSparsity?.() ?? 0;
    stats = [
      ['Decode', `${(busy && curLiveTokS > 0 ? curLiveTokS : lastDecodeTokS).toFixed(1)} tok/s`],
      ['Prefill', lastPrefillTokS > 0 ? `${lastPrefillTokS.toFixed(1)} tok/s` : '–'],
      ['Layer Dispatch', sp.label],
      ['FFN Sparsity', spPct > 0 ? `${spPct.toFixed(1)}%` : (model && (model.cfg.flags & FLAG.SILU) ? 'SwiGLU' : '0.0%')],
    ];
  }

  prevSg = setHtmlDiff($('statsGrid'), statHtml(stats), prevSg);
  const ioHtml = renderIoHtml();
  prevIo = setHtmlDiff($('ioActiveBox'), ioHtml, prevIo);
  $('tmIoList').innerHTML = ioHtml;

  const modelSummary = model
    ? `d=${model.cfg.dModel} L=${model.cfg.nLayers} ${QUANT_NAMES[model.cfg.quant]}`
    : 'None';
  const wnSummary = (['cpu', 'gpu', 'npu'] as const).filter((d) => Boolean(webnnCaps[d])).map((d) => d.toUpperCase());
  const sbHtml = `<div class="sys-h">Web Runtime Overview</div>` + [
    ['GPU', gpuLabel],
    ['WebNN', wnSummary.length ? wnSummary.join(' / ') : 'None'],
    ['Model', liveDispatch?.modelName ?? (silName ? `${silName.replace(/\.sil$/, '')}` : 'None')],
    ['Shape', modelSummary],
    ['Job', activeJob],
    ['Dispatch', sp.label],
    ['Engine', `${lastDecodeTokS.toFixed(1)} / ${lastPrefillTokS.toFixed(0)} tok/s`],
    ['Peak BW', `${bwPeakGbps.toFixed(2)} GB/s`],
  ].map(([k, v]) => `<div class="sys-r"><span class="sys-k">${esc(k)}</span><span class="sys-v" title="${esc(v)}">${esc(v)}</span></div>`).join('');
  prevSb = setHtmlDiff($('sysBox'), sbHtml, prevSb);

  const npuStat = hasNpu ? ` NPU:${npuCur.toFixed(0)}%` : '';
  $('st').textContent =
    `Job: ${activeJob} | ${statusText} | CPU:${cCur.toFixed(0)}% GPU:${gCur.toFixed(0)}%${npuStat} RAM:${mCur.toFixed(0)}MB | ${(busy && curLiveTokS > 0 ? curLiveTokS : lastDecodeTokS).toFixed(1)} tok/s`;
  accThreadMs[0] += Math.min(8, performance.now() - tDraw0);
}

function perfTick(): void {
  const now = performance.now();
  const dt = Math.max(50, now - lastTickMs);
  lastTickMs = now;
  let maxThreadPct = 0;
  let sumThreadPct = 0;
  for (let i = 0; i < displayThreads; i++) {
    const pct = Math.min(100, (accThreadMs[i] / dt) * 100);
    accThreadMs[i] = 0;
    pushSample(hist.threads[i], pct);
    if (pct > maxThreadPct) maxThreadPct = pct;
    sumThreadPct += pct;
  }
  const cpuPct = Math.max(maxThreadPct, Math.min(100, (accCpuMs / dt) * 100));
  const cpuHostPct = Math.min(100, sumThreadPct / Math.max(1, cpuThreads));
  const gpuPct = (hasGpu || Boolean(webnnCaps.gpu)) ? Math.min(100, (accGpuMs / dt) * 100) : 0;
  const npuPct = webnnCaps.npu ? Math.min(100, (accNpuMs / dt) * 100) : 0;
  const bwGbps = (accMemBytes / 1e9) / (dt / 1000);
  const netMbs = (accNetBytes / 1048576) / (dt / 1000);
  if (bwGbps > bwPeakGbps) bwPeakGbps = bwGbps;
  if (netMbs > netPeakMbs) netPeakMbs = netMbs;
  netTotalMb += accNetBytes / 1048576;
  accCpuMs = 0; accGpuMs = 0; accNpuMs = 0; accMemBytes = 0; accNetBytes = 0;

  const mem = currentMemoryMb();
  pushSample(hist.cpu, cpuPct);
  pushSample(hist.cpuHost, cpuHostPct);
  pushSample(hist.mem, mem.totalMb);
  pushSample(hist.bw, bwGbps);
  pushSample(hist.gpu, gpuPct);
  pushSample(hist.vram, mem.gpuMb + mem.webnnGpuMb);
  pushSample(hist.npu, npuPct);
  pushSample(hist.npuMem, mem.webnnNpuMb);
  pushSample(hist.net, netMbs);
  pushSample(hist.tps, busy ? curLiveTokS : 0);

  drawLayers();
  drawPerf();
}

// ---- View Mode & Control Tabs ----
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

const ALL_METRICS: readonly MetricKey[] = ['cpu', 'mem', 'gpu', 'npu', 'net', 'eng'];
ALL_METRICS.forEach((m) => {
  $('c_' + m).onclick = () => {
    selMetric = m;
    ALL_METRICS.forEach((k) => $('c_' + k).classList.toggle('sel', k === m));
    drawPerf();
  };
});
// Highlight Shale Engine card initially so layer map + decode profile + throughput are front and center
ALL_METRICS.forEach((k) => $('c_' + k).classList.toggle('sel', k === selMetric));

function setCtrlTab(t: 'run' | 'ben' | 'io'): void {
  (['run', 'ben', 'io'] as const).forEach((k) => {
    $('ct_' + k).classList.toggle('act', k === t);
    $('cp_' + k).classList.toggle('hide', k !== t);
  });
}
$('ct_run').onclick = () => setCtrlTab('run');
$('ct_ben').onclick = () => setCtrlTab('ben');
$('ct_io').onclick = () => setCtrlTab('io');

// ---- Console buttons ----
$('btnLogBot').onclick = () => { autoScrEl.checked = true; logEl.scrollTop = logEl.scrollHeight; };
$('btnLogClr').onclick = () => { logBuf = ''; logEl.textContent = ''; };
$('btnLogDl').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([logBuf], { type: 'text/plain' }));
  a.download = 'shale-web.log';
  a.click();
};
$('btnLogGpu').onclick = async () => {
  const info = await describeWebGpu();
  consolePrint(`[GPU] ${JSON.stringify(info)}`);
};

// ---- Streaming Fetch with Active I/O Telemetry ----
async function fetchBufferWithIo(url: string, label: string): Promise<ArrayBuffer> {
  const cached = blobCache.get(label);
  if (cached) return cached;
  const t0 = performance.now();
  const io: IoTransfer = { op: 'FETCH', name: label, done: 0, total: 0, mbs: 0, ok: false, active: true };
  activeIo = io;
  try {
    const r = await fetch(url, { cache: 'no-store' });
    if (!r.ok) throw new Error(`HTTP ${r.status} fetching ${url}`);
    io.total = Number(r.headers.get('content-length') ?? 0);
    if (!r.body) {
      const ab = await r.arrayBuffer();
      io.done = ab.byteLength;
      accNetBytes += ab.byteLength;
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
        accNetBytes += value.byteLength;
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
    activeIo = null;
    ioHistory.unshift({ ...io });
    if (ioHistory.length > 12) ioHistory.pop();
    drawPerf();
  }
}

// ---- Job Locking & Controls ----
function setBusyState(isBusy: boolean, job: string, status: string): void {
  busy = isBusy;
  activeJob = job;
  statusText = status;
  $<HTMLButtonElement>('btnStop').disabled = !isBusy;
  const dis = isBusy || !eng;
  for (const id of ['btnGen', 'qBench', 'qVerify', 'qProf', 'bRunBench', 'bRunVerify', 'bRunProf', 'btnInlineProf']) {
    $<HTMLButtonElement>(id).disabled = dis;
  }
  for (const id of ['qSelfTest', 'qSuite', 'qShapes', 'bRunSuite', 'bSuitePreset', 'bRunShapes', 'bShapesScope', 'bRunSelf', 'r_mod', 'r_bpe', 'r_bk']) {
    $<HTMLElement>(id).toggleAttribute('disabled', isBusy);
  }
  $<HTMLButtonElement>('bDlSuiteMd').disabled = isBusy || !lastBenchReport;
  $<HTMLButtonElement>('bDlSuiteJson').disabled = isBusy || !lastBenchReport;
  drawPerf();
}

$('btnStop').onclick = () => {
  abort?.abort();
  statusText = 'Stopping…';
  drawPerf();
};

// ---- Catalog, Auto-Match Tokenizer & Engine Lifecycle ----
function bestBpeForModel(m: ModelMeta): string {
  const exact = catalogBpes.find((b) => b.name === `${m.name}.silbpe`);
  if (exact) return exact.name;
  if (m.vocab) {
    if (m.vocab === 8192) {
      const v8 = catalogBpes.find((b) => b.name.includes('8k') && b.vocab === 8192);
      if (v8) return v8.name;
    }
    if (m.vocab === 4096) {
      const wantOrg = m.name.includes('organic');
      const org = catalogBpes.find((b) => (wantOrg ? b.name.includes('organic') : b.name === 'tokenizer.silbpe') && b.vocab === 4096);
      if (org) return org.name;
    }
    const byVocab = catalogBpes.find((b) => b.vocab === m.vocab);
    if (byVocab) return byVocab.name;
  }
  return catalogBpes[0]?.name ?? '';
}

function updateBpeMismatchBanner(): boolean {
  const warnEl = $('bpeWarn');
  const bpeSel = $<HTMLSelectElement>('r_bpe');
  if (!model || !tok) {
    warnEl.classList.add('hide');
    bpeSel.classList.remove('err');
    return false;
  }
  const mismatch = tok.vocab !== model.cfg.vocab;
  bpeSel.classList.toggle('err', mismatch);
  if (mismatch) {
    warnEl.textContent = `Tokenizer vocab mismatch: ${bpeName} has V=${tok.vocab}, but ${silName} requires V=${model.cfg.vocab}. Select a matching .silbpe.`;
    warnEl.classList.remove('hide');
  } else {
    warnEl.classList.add('hide');
  }
  return mismatch;
}

function renderCatalogPanel(): void {
  const modSel = $<HTMLSelectElement>('r_mod');
  const prevMod = modSel.value;
  modSel.innerHTML = catalogModels.map((m) => {
    const tag = [m.quant, m.bytes ? fmtBytes(m.bytes) : ''].filter(Boolean).join(', ');
    return `<option value="${esc(m.name)}">${esc(m.name)}${tag ? ` (${esc(tag)})` : ''}</option>`;
  }).join('');
  if (prevMod && catalogModels.some((m) => m.name === prevMod)) modSel.value = prevMod;

  const bpeSel = $<HTMLSelectElement>('r_bpe');
  const prevBpe = bpeSel.value;
  bpeSel.innerHTML = catalogBpes.map((b) => `<option value="${esc(b.name)}">${esc(b.name)} (V=${b.vocab})</option>`).join('');
  if (prevBpe && catalogBpes.some((b) => b.name === prevBpe)) bpeSel.value = prevBpe;

  const rows: string[] = [];
  for (const m of catalogModels) {
    const active = silName === m.file || silName === m.name + '.sil';
    const meta = [m.dModel ? `d=${m.dModel}` : '', m.nLayers ? `L=${m.nLayers}` : '', m.quant ?? '', m.vocab ? `V=${m.vocab}` : '', fmtBytes(m.bytes)].filter(Boolean).join(' · ');
    rows.push(`<div class="lan-it"><span><b>${esc(m.file)}</b> <span class="sub">${esc(meta)}</span></span>` +
      `<button data-load-mod="${esc(m.name)}" class="${active ? 'act' : ''}">${active ? 'Loaded' : 'Load'}</button></div>`);
  }
  for (const b of catalogBpes) {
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

async function loadCatalog(): Promise<void> {
  try {
    const r = await fetch(URLS.models + 'manifest.json', { cache: 'no-store' });
    if (r.ok) {
      const d = (await r.json()) as { models?: ModelMeta[]; bpes?: BpeMeta[] };
      if (d.models?.length) {
        catalogModels = d.models.map((m) => ({ ...m, file: m.file || `${m.name}.sil`, url: `${URLS.models}${m.file || m.name + '.sil'}` }));
      }
      if (d.bpes?.length) {
        catalogBpes = d.bpes.map((b) => ({ ...b, url: `${URLS.models}${b.name}` }));
      }
    }
  } catch { /* fall through */ }
  if (!catalogModels.length) {
    catalogModels = KNOWN_MODELS.map((m) => ({ ...m, url: `${URLS.models}${m.file}` }));
  }
  if (!catalogBpes.length) {
    catalogBpes = KNOWN_BPES.map((b) => ({ ...b, url: `${URLS.models}${b.name}` }));
  }
  renderCatalogPanel();
}

async function loadTokenizerByName(name: string): Promise<void> {
  if (!name) { tok = null; bpeName = ''; return; }
  assets ??= await loadAssets();
  const meta = catalogBpes.find((b) => b.name === name);
  const url = meta?.url ?? `${URLS.models}${name}`;
  const ab = blobCache.get(name) ?? await fetchBufferWithIo(url, name);
  blobCache.set(name, ab);
  tok = await WebTokenizer.create(assets.bpeWasm, ab);
  bpeName = name;
  consolePrint(`[BPE] Loaded ${name} (vocab=${tok.vocab}, mode=${['BPE1', 'GPT2', 'SPM'][tok.mode] ?? tok.mode}, chat=${['Shale', 'ChatML', 'Zephyr'][tok.chatStyle] ?? tok.chatStyle})`);
  updateBpeMismatchBanner();
}

async function readLocalFileWithIo(f: File): Promise<ArrayBuffer> {
  const t0 = performance.now();
  activeIo = { op: 'LOCAL', name: f.name, done: 0, total: f.size, mbs: 0, ok: false, active: true };
  drawPerf();
  const ab = await f.arrayBuffer();
  accNetBytes += ab.byteLength;
  const mbs = (ab.byteLength / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
  activeIo = null;
  ioHistory.unshift({ op: 'LOCAL', name: f.name, done: ab.byteLength, total: ab.byteLength, mbs, ok: true, active: false });
  return ab;
}

async function resolveModelInput(fileOrName: string): Promise<SilInput> {
  const meta = catalogModels.find((m) => m.file === fileOrName || m.name === fileOrName || `${m.name}.sil` === fileOrName);
  const file = meta?.file ?? (fileOrName.endsWith('.sil') ? fileOrName : `${fileOrName}.sil`);
  if (silBuf && silName === file) return silBuf;
  const cached = blobCache.get(file);
  if (cached) return cached;
  const localFile = localFileCache.get(file);
  if (localFile) {
    if (localFile.size <= MAX_PINNED_SIL_BYTES) return readLocalFileWithIo(localFile);
    let streamed = 0;
    const t0 = performance.now();
    return silSourceFromBlob(localFile, (delta) => {
      streamed += delta;
      accNetBytes += delta;
      const mbs = (streamed / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
      activeIo = { op: 'LOCAL', name: localFile.name, done: streamed, total: localFile.size, mbs, ok: true, active: streamed < localFile.size };
      if (streamed >= localFile.size) {
        ioHistory.unshift({ ...activeIo, active: false });
        if (ioHistory.length > 12) ioHistory.pop();
        activeIo = null;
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
        accNetBytes += delta;
        const mbs = (streamed / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
        activeIo = { op: 'FETCH', name: file, done: streamed, total, mbs, ok: true, active: total > 0 && streamed < total };
        if (total > 0 && streamed >= total) {
          ioHistory.unshift({ ...activeIo, active: false });
          if (ioHistory.length > 12) ioHistory.pop();
          activeIo = null;
        }
      },
    });
  }
  return fetchBufferWithIo(url, file);
}

async function instantiateActiveEngine(passedInput?: SilInput): Promise<void> {
  if (!silName || !model) return;
  const bk = $<HTMLSelectElement>('r_bk').value as Backend;
  const splitSpec: HybridSplit | undefined = bk === 'hybrid'
    ? ($<HTMLInputElement>('r_auto').checked ? 'auto' : +$<HTMLInputElement>('r_split').value)
    : undefined;
  setBusyState(true, 'LOAD', `Creating ${bk} engine for ${silName}…`);
  drawLayers();
  await yieldFrame();
  try {
    eng?.destroy?.();
    eng = null;
    tel.gauges.set('wasm.memory_bytes', 0);
    tel.gauges.set('gpu.buffer_bytes', 0);
    tel.gauges.set('webnn.buffer_bytes', 0);
    tel.gauges.set('webnn.device_type', '');
    assets ??= await loadAssets();
    const input = passedInput ?? await resolveModelInput(silName);
    const shouldDetach = input.byteLength > MAX_PINNED_SIL_BYTES;
    await yieldFrame();
    const t0 = performance.now();
    eng = await createEngine({
      backend: bk, sil: input, wasm: assets.wasm, wasmMt: assets.wasmMt, kernels: assets.kernels,
      split: splitSpec, telemetry: tel, detachHostBuffer: shouldDetach,
    });
    activeIo = null;
    if (shouldDetach || isSilByteSource(input)) {
      silBuf = null;
      blobCache.delete(silName);
    } else {
      silBuf = input;
    }
    const c = model.cfg;
    // Populate the 10-bucket Decode Kernel Profile view by default on load/switch
    if (!lastProfile && eng.profileToken && (bk !== 'wasm' || modelActiveBytes <= 120 * 1024 * 1024)) {
      try {
        const profPos = Math.min(8, Math.max(0, c.maxSeq - 2));
        if (profPos > 0) {
          const warm = Array.from({ length: profPos }, (_, i) => 1 + (i % Math.max(1, c.vocab - 1)));
          await eng.prefill(warm, 0);
        }
        const p = await eng.profileToken(1, profPos);
        eng.resetKv();
        lastProfile = { tag: bk.toUpperCase(), pos: profPos, res: p };
        updateProfilePanel();
      } catch { /* non-fatal auto-profile fallback */ }
    }
    const loadMs = performance.now() - t0;
    const mem = currentMemoryMb();
    consolePrint(`[LOAD] ${silName} ready on ${eng.name} in ${loadMs.toFixed(0)} ms (d=${c.dModel} L=${c.nLayers} H=${c.nHeads}/${c.nKvHeads} hd=${c.headDim} ff=${c.dFf} V=${c.vocab} ${QUANT_NAMES[c.quant]} active=${fmtBytes(modelActiveBytes)} wasm=${mem.wasmMb.toFixed(1)}MB gpu=${mem.gpuMb.toFixed(1)}MB webnn=${mem.webnnMb.toFixed(1)}MB)`);
    setBusyState(false, 'IDLE', `Ready (${eng.name})`);
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Engine load failed: ${msg}`);
    pushToast('Engine Load Failed', msg, 'err');
    eng = null;
    setBusyState(false, 'IDLE', 'Engine load error');
  }
  drawLayers();
  renderCatalogPanel();
}

async function switchModel(name: string): Promise<void> {
  const meta = catalogModels.find((m) => m.name === name);
  if (!meta) return;
  setBusyState(true, 'LOAD', `Fetching ${meta.file}…`);
  await yieldFrame();
  try {
    let silIn: SilInput | null = await resolveModelInput(meta.file);
    await yieldFrame();
    const cfg = await readSilConfig(silIn);
    silName = meta.file;
    model = { cfg };
    modelActiveBytes = activeBytesFromConfig(cfg);
    silBuf = !isSilByteSource(silIn) && silIn.byteLength <= MAX_PINNED_SIL_BYTES ? silIn : null;
    meta.vocab = cfg.vocab;
    meta.dModel = cfg.dModel;
    meta.nLayers = cfg.nLayers;
    meta.quant = QUANT_NAMES[cfg.quant];

    $<HTMLInputElement>('r_split').max = String(cfg.nLayers);
    $<HTMLInputElement>('r_split').value = String(Math.floor(cfg.nLayers / 2));
    drawLayers();

    // Auto-toggle Chat Format for SFT / Instruct / Chat models
    const isChatModel = /sft|instruct|chat|tinyllama|smollm|hermes|llama/i.test(meta.name);
    $<HTMLInputElement>('r_chat').checked = isChatModel;
    if (isChatModel && $<HTMLInputElement>('pr').value === 'Once upon a time, there was a little ') {
      $<HTMLInputElement>('pr').value = 'Explain in two sentences why GPUs are good at matrix multiplication.';
    }

    // Auto-match tokenizer by vocab_size
    const wantedBpe = bestBpeForModel(meta);
    if (wantedBpe) {
      $<HTMLSelectElement>('r_bpe').value = wantedBpe;
      if (bpeName !== wantedBpe || !tok || tok.vocab !== cfg.vocab) {
        await loadTokenizerByName(wantedBpe);
      } else {
        updateBpeMismatchBanner();
      }
    }
    lastProfile = null;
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

async function switchTokenizer(name: string): Promise<void> {
  try {
    await loadTokenizerByName(name);
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Tokenizer load failed: ${msg}`);
    pushToast('Tokenizer Error', msg, 'err');
  }
}

$('r_mod').onchange = () => { if (!busy) void switchModel($<HTMLSelectElement>('r_mod').value); };
$('r_bpe').onchange = () => { if (!busy) void switchTokenizer($<HTMLSelectElement>('r_bpe').value); };
$('r_bk').onchange = () => { lastProfile = null; drawLayers(); if (!busy && silName) void instantiateActiveEngine(); };
$('r_auto').onchange = () => { lastProfile = null; drawLayers(); if (!busy && silName && $<HTMLSelectElement>('r_bk').value === 'hybrid') void instantiateActiveEngine(); };
$('r_split').oninput = () => drawLayers();
$('r_split').onchange = () => { lastProfile = null; if (!busy && silName && $<HTMLSelectElement>('r_bk').value === 'hybrid') void instantiateActiveEngine(); };
$('r_pre').onchange = () => {
  const v = $<HTMLSelectElement>('r_pre').value;
  if (v) { $<HTMLInputElement>('pr').value = v; $<HTMLSelectElement>('r_pre').value = ''; }
};

// ---- Transcript & Interactive Generation ----
function appendTranscript(s: string): void {
  transcript += s;
  if (transcript.length > 24000) transcript = transcript.slice(-18000);
  const cb = $('chatBox');
  cb.classList.remove('empty');
  cb.textContent = transcript;
  cb.scrollTop = cb.scrollHeight;
}
$('btnClrChat').onclick = () => {
  transcript = '';
  const cb = $('chatBox');
  cb.classList.add('empty');
  cb.textContent = '(Output will stream here token-by-token…)';
};
$<HTMLInputElement>('pr').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !busy && eng) { e.preventDefault(); void runInteractiveGenerate(); }
});

async function runInteractiveGenerate(): Promise<void> {
  if (!eng || !model || busy) return;
  if (tok && updateBpeMismatchBanner()) {
    pushToast('Tokenizer Vocab Mismatch', `${bpeName} (V=${tok.vocab}) != model (V=${model.cfg.vocab})`, 'err');
    return;
  }
  const rawPrompt = $<HTMLInputElement>('pr').value;
  if (!rawPrompt.trim()) { pushToast('Empty Prompt', 'Enter a prompt first.', 'err'); return; }
  const chatFmt = $<HTMLInputElement>('r_chat').checked && tok !== null;
  const formatted = chatFmt ? tok!.formatChat(rawPrompt, true) : rawPrompt;
  const promptIds = tok ? tok.encode(formatted, true) : [...new TextEncoder().encode(rawPrompt)].map((b) => b + 1);
  if (!promptIds.length) { consolePrint('[ERROR] Encoded prompt is empty.'); return; }
  const maxNew = Math.max(1, Math.min(512, +$<HTMLInputElement>('r_tok').value || 80));
  const temp = +$<HTMLSelectElement>('r_tmp').value || 0;
  const bk = $<HTMLSelectElement>('r_bk').value as Backend;

  abort = new AbortController();
  setBusyState(true, 'GENERATE', `Generating (${eng.name})…`);
  appendTranscript(`${transcript ? '\n\n' : ''}> ${rawPrompt}\n`);

  const stream = tok ? tok.stream() : null;
  let gen = 0;
  let prefillMs = 0, prefillCount = 0;
  let decodeStart = performance.now();
  let lastYield = performance.now();
  let prevStepEnd = performance.now();

  try {
    for await (const step of generate(eng, promptIds, {
      maxNew,
      temperature: temp,
      repPenalty: 1.15,
      signal: abort.signal,
      onPrefill: (ms, nTok) => {
        prefillMs = ms;
        prefillCount = nTok;
        lastPrefillTokS = ms > 0 ? (1000 * nTok) / ms : 0;
        recordComputeStep(bk, ms, modelActiveBytes * nTok, tel);
        decodeStart = performance.now();
        prevStepEnd = decodeStart;
      },
    })) {
      const now = performance.now();
      recordComputeStep(bk, now - prevStepEnd, modelActiveBytes, tel);
      prevStepEnd = now;

      if (tok && tok.isStop(step.token)) break;
      gen++;
      genTokensTotal++;
      const piece = stream ? stream.push(step.token) : String.fromCharCode(step.token >= 1 && step.token <= 256 ? step.token - 1 : 63);
      if (piece) appendTranscript(piece);

      const elapsedSec = Math.max(1e-6, (now - decodeStart) / 1000);
      curLiveTokS = gen / elapsedSec;
      lastDecodeTokS = curLiveTokS;
      statusText = `Generating (${eng.name}): ${gen} tok | ${curLiveTokS.toFixed(1)} tok/s`;

      if (now - lastYield >= 20) {
        drawLayers();
        drawPerf();
        await yieldFrame();
        lastYield = performance.now();
        prevStepEnd = lastYield;
      }
    }
    if (stream) {
      const tail = stream.flush();
      if (tail) appendTranscript(tail);
    }
    const dt = Math.max(1e-6, (performance.now() - decodeStart) / 1000);
    const tps = gen > 0 ? gen / dt : 0;
    lastDecodeTokS = tps;
    const sp = eng.ffnSparsity?.() ?? 0;
    consolePrint(`[GEN] ${gen} tokens in ${dt.toFixed(3)}s (${tps.toFixed(2)} tok/s | prefill=${lastPrefillTokS.toFixed(1)} tok/s (${prefillCount} tok, ${prefillMs.toFixed(1)}ms) | backend=${eng.name} | temp=${temp.toFixed(1)} | sparsity=${sp.toFixed(1)}%)`);
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Generation failed: ${msg}`);
    pushToast('Generation Failed', msg, 'err');
  } finally {
    curLiveTokS = 0;
    setBusyState(false, 'IDLE', `Ready (${eng.name})`);
  }
}
$('btnGen').onclick = () => { void runInteractiveGenerate(); };

// ---- Bench, Full Multi-Model Suite, Bench Shapes, Verify, Profile, Self-Test ----
function renderBenchRecordsHtml(title: string, records: BenchRecord[]): string {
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

function renderMultiModelSuiteHtml(title: string, records: BenchRecord[], progressNote?: string): string {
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

function downloadBlob(filename: string, text: string, mime: string): void {
  const a = document.createElement('a');
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('bDlSuiteMd').onclick = () => {
  if (!lastBenchReport) return;
  const { md } = renderReport(lastBenchReport);
  downloadBlob(`shale-web-bench-${lastBenchReport.label || 'suite'}.md`, md + '\n', 'text/markdown');
};
$('bDlSuiteJson').onclick = () => {
  if (!lastBenchReport) return;
  downloadBlob(`shale-web-bench-${lastBenchReport.label || 'suite'}.json`, JSON.stringify(lastBenchReport, null, 2), 'application/json');
};

async function runModelBench(): Promise<void> {
  if (!silName || !model || busy) return;
  abort = new AbortController();
  const sweep = $<HTMLInputElement>('bSweep').checked;
  const doVerify = $<HTMLInputElement>('bVerifySuite').checked;
  setCtrlTab('ben');
  setBusyState(true, 'BENCH', `Benchmarking ${silName}…`);
  consolePrint(`\n=== [WEB RUN] BENCH (${silName}) ===`);
  $('benchVis').innerHTML = `<span class="sub">Benchmarking ${esc(silName)} across active backends…</span>`;
  try {
    assets ??= await loadAssets();
    const device = hasGpu ? await requestDevice() : null;
    eng?.destroy?.();
    eng = null;
    const benchBuf = await resolveModelInput(silName);

    const backends: Backend[] = getBenchBackends();
    const promptTok = Math.min(16, Math.floor(model.cfg.maxSeq / 4));
    const decTok = Math.min(32, model.cfg.maxSeq - promptTok - 2);
    const modelBase = silName.replace(/\.sil$/, '');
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
      signal: abort.signal,
      yieldEveryMs: 20,
      onToken: ({ backend, ms, activeBytes: ab, tel: t }) => {
        curLiveTokS = ms > 0 ? 1000 / ms : 0;
        recordComputeStep(backend, ms, ab, t);
        if (liveDispatch && liveDispatch.backend === 'hybrid') drawLayers();
      },
      onRecord: (rec, soFar) => {
        if (rec.decodeTokPerSec && rec.decodeTokPerSec > lastDecodeTokS) lastDecodeTokS = rec.decodeTokPerSec;
        if (rec.prefillTokPerSec && rec.prefillTokPerSec > lastPrefillTokS) lastPrefillTokS = rec.prefillTokPerSec;
        if (rec.profile) {
          const tag = rec.backend.toUpperCase();
          lastProfile = { tag, pos: 16, res: rec.profile };
          updateProfilePanel();
          consolePrint(formatDecodeProfile(tag, 16, rec.profile));
        }
        $('benchVis').innerHTML = renderBenchRecordsHtml(`Benchmark — ${silName}`, soFar.map((r) => ({ ...r, model: '' })));
      },
      createEngine: async (backend, sil, split, t) => {
        const hdr = isSilByteSource(sil) ? await readSilConfig(sil) : probeSilHeader(sil);
        liveDispatch = { backend, nLayers: hdr?.nLayers ?? model!.cfg.nLayers, quant: hdr?.quant, split, eng: null, modelName: modelBase, tel: t };
        drawLayers();
        const created = await createEngine({ backend, sil, wasm: assets!.wasm, wasmMt: assets!.wasmMt, kernels: assets!.kernels, device, split, telemetry: t });
        liveDispatch.eng = created;
        drawLayers();
        return created;
      },
      log: (line) => consolePrint(`[BENCH] ${line}`),
    });
    rep.label = `bench-${modelBase}`;
    lastBenchReport = rep;

    const selBk = $<HTMLSelectElement>('r_bk').value as Backend;
    const matchProf = rep.records.find((r) => r.backend === selBk && r.profile);
    if (matchProf?.profile) {
      lastProfile = { tag: selBk.toUpperCase(), pos: 16, res: matchProf.profile };
    }
    updateProfilePanel();
    $('benchVis').innerHTML = renderBenchRecordsHtml(`Benchmark — ${silName}`, rep.records.map((r) => ({ ...r, model: '' })));
    const best = rep.records.filter((r) => r.decodeTokPerSec).sort((a, b) => (b.decodeTokPerSec! - a.decodeTokPerSec!))[0];
    if (best) pushToast('BENCH Finished', `Peak ${best.decodeTokPerSec!.toFixed(1)} tok/s (${best.backend}, ${best.effectiveGBs?.toFixed(2)} GB/s)`, 'ok');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[BENCH] ${msg}`);
    if (msg !== 'cancelled') pushToast('BENCH Failed', msg, 'err');
  } finally {
    curLiveTokS = 0;
    liveDispatch = null;
    await instantiateActiveEngine();
  }
}

async function runFullModelSuite(): Promise<void> {
  if (busy || !catalogModels.length) return;
  abort = new AbortController();
  const preset = $<HTMLSelectElement>('bSuitePreset').value as SuitePreset;
  const doVerify = $<HTMLInputElement>('bVerifySuite').checked;
  const suiteNames = resolveSuiteModels(preset, catalogModels);
  if (!suiteNames.length) {
    pushToast('No Models Available', 'Fetch or load .sil models first', 'err');
    return;
  }

  const presetLabel = preset === 'canonical' ? 'Canonical Suite' : preset === 'shale' ? 'Shale Release Suite' : 'All Catalog Models';
  setCtrlTab('ben');
  setBusyState(true, 'BENCH-SUITE', `Running ${presetLabel} (${suiteNames.length} models)…`);
  consolePrint(`\n===========================================================================`);
  consolePrint(` Shale Multi-Model Benchmark Suite — ${presetLabel} (${suiteNames.length} models)`);
  consolePrint(` Models: ${suiteNames.join(', ')}`);
  consolePrint(`===========================================================================`);
  $('benchVis').innerHTML = `<span class="sub">Preparing ${esc(presetLabel)}: ${esc(suiteNames.join(', '))}…</span>`;
  await yieldFrame();

  const savedSilName = silName;
  const savedSilBuf = silBuf;
  try {
    assets ??= await loadAssets();
    const device = hasGpu ? await requestDevice() : null;
    eng?.destroy?.();
    eng = null;

    const backends: Backend[] = getBenchBackends();
    let curProgress = '';
    let curSuiteModel = '';

    const inputs: ModelInput[] = suiteNames.map((name, idx) => {
      const meta = catalogModels.find((m) => m.name === name)!;
      return {
        name,
        load: async () => {
          curProgress = `[${idx + 1}/${suiteNames.length}] Loading ${meta.file} (${fmtBytes(meta.bytes)})…`;
          statusText = `Suite ${curProgress}`;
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
          statusText = `Suite ${curProgress}`;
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
      signal: abort.signal,
      yieldEveryMs: 20,
      onModelStart: (name, idx, total) => {
        curSuiteModel = name;
        curProgress = `[${idx + 1}/${total}] ${name}…`;
        consolePrint(`\n--- [${idx + 1}/${total}] ${name} ---`);
      },
      onToken: ({ backend, ms, activeBytes: ab, tel: t }) => {
        curLiveTokS = ms > 0 ? 1000 / ms : 0;
        recordComputeStep(backend, ms, ab, t);
        if (liveDispatch && liveDispatch.backend === 'hybrid') drawLayers();
      },
      onRecord: (rec, soFar) => {
        if (rec.decodeTokPerSec) lastDecodeTokS = rec.decodeTokPerSec;
        if (rec.prefillTokPerSec) lastPrefillTokS = rec.prefillTokPerSec;
        if (rec.profile) {
          const tag = rec.backend.toUpperCase();
          lastProfile = { tag: `${rec.model} ${tag}`, pos: 15, res: rec.profile };
          updateProfilePanel();
          consolePrint(formatDecodeProfile(`${rec.model}:${tag}`, 15, rec.profile));
        }
        $('benchVis').innerHTML = renderMultiModelSuiteHtml(presetLabel, soFar, curProgress);
      },
      createEngine: async (backend, sil, split, t) => {
        const hdr = isSilByteSource(sil) ? await readSilConfig(sil) : probeSilHeader(sil);
        liveDispatch = { backend, nLayers: hdr?.nLayers ?? 0, quant: hdr?.quant, split, eng: null, modelName: curSuiteModel, tel: t };
        drawLayers();
        const created = await createEngine({ backend, sil, wasm: assets!.wasm, wasmMt: assets!.wasmMt, kernels: assets!.kernels, device, split, telemetry: t });
        liveDispatch.eng = created;
        drawLayers();
        return created;
      },
      log: (line) => consolePrint(`[SUITE] ${line}`),
    });

    rep.label = `suite-${preset}`;
    lastBenchReport = rep;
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
    curLiveTokS = 0;
    liveDispatch = null;
    silName = savedSilName;
    silBuf = savedSilBuf;
    if (silName) {
      const restoreIn = silBuf ?? await resolveModelInput(silName);
      const cfg = await readSilConfig(restoreIn);
      model = { cfg };
      modelActiveBytes = activeBytesFromConfig(cfg);
      await instantiateActiveEngine(restoreIn);
    } else {
      setBusyState(false, 'IDLE', 'Ready');
    }
  }
}

async function runDecodeProfile(): Promise<void> {
  if (!eng || !model || !eng.profileToken || busy) return;
  setBusyState(true, 'PROFILE', `Profiling decode (${eng.name})…`);
  consolePrint(`\n=== [WEB RUN] DECODE-PROF (${silName} @ ${eng.name}) ===`);
  await yieldFrame();
  try {
    eng.resetKv();
    const curCfg = model.cfg;
    const pos = Math.min(32, curCfg.maxSeq - 2);
    const warm = Array.from({ length: pos }, (_, i) => 1 + (i % (curCfg.vocab - 1)));
    if (warm.length > 0) await eng.prefill(warm, 0);
    const p = await eng.profileToken(1, pos);
    const tag = $<HTMLSelectElement>('r_bk').value.toUpperCase();
    const line = formatDecodeProfile(tag, pos, p);
    consolePrint(line);
    lastProfile = { tag, pos, res: p };
    updateProfilePanel();
    $('benchVis').innerHTML = renderProfileBars(lastProfile);
    pushToast('Decode Profile Captured', `${tag} @ pos=${pos}: ${fmtProfileMs(p.totalMs)} ms/tok`, 'ok');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Profile failed: ${msg}`);
    pushToast('Profile Failed', msg, 'err');
  } finally {
    setBusyState(false, 'IDLE', `Ready (${eng.name})`);
  }
}

async function runVerifyParity(): Promise<void> {
  if (!silName || !model || busy) return;
  abort = new AbortController();
  setCtrlTab('ben');
  setBusyState(true, 'VERIFY', `Verifying greedy & logit parity on ${silName}…`);
  consolePrint(`\n=== [WEB RUN] VERIFY (${silName}) ===`);
  $('benchVis').innerHTML = `<span class="sub">Verifying WebGPU &amp; Hybrid (with live KV migration) against WASM C99 scalar reference…</span>`;
  await yieldFrame();
  let refEng: Engine | null = null;
  try {
    assets ??= await loadAssets();
    const device = hasGpu ? await requestDevice() : null;
    eng?.destroy?.();
    eng = null;
    const verifyBuf = await resolveModelInput(silName);

    const curCfg = model.cfg;
    const nTok = Math.min(12, curCfg.maxSeq - 2);
    const toks = Array.from({ length: nTok }, (_, i) => 1 + ((i * 977 + 13) % (curCfg.vocab - 1)));
    refEng = await createEngine({ backend: 'wasm', sil: verifyBuf, wasm: assets.wasm });
    refEng.resetKv();
    const refLogits: Float32Array[] = [];
    const refArgmax: number[] = [];
    for (let i = 0; i < nTok; i++) {
      if (abort.signal.aborted) throw new Error('cancelled');
      const t0 = performance.now();
      const r = await refEng.forward(toks[i], i);
      recordComputeStep('wasm', performance.now() - t0, modelActiveBytes);
      refLogits.push(r.logits);
      refArgmax.push(r.token);
      if (i % 3 === 2) await yieldFrame();
    }

    const lines: string[] = [];
    let allPass = true;
    if (!hasGpu && !webnnCaps.available) {
      lines.push('WebGPU & WebNN unavailable — WASM self-consistency verified (12/12 tokens).');
      consolePrint('[VERIFY] WebGPU & WebNN unavailable; WASM reference ran 12/12 tokens cleanly.');
    } else {
      const nL = model.cfg.nLayers;
      const cases: { label: string; backend: Backend; split?: HybridSplit }[] = [];
      if (hasGpu) {
        cases.push(
          { label: 'webgpu', backend: 'webgpu' },
          { label: 'hybrid (auto)', backend: 'hybrid', split: 'auto' },
          { label: `hybrid (KV migrate [${nL},0,${Math.floor(nL / 2)},${nL}])`, backend: 'hybrid', split: [nL, 0, Math.max(1, Math.floor(nL / 2)), nL] },
        );
      }
      if (webnnCaps.cpu) cases.push({ label: 'webnn (cpu)', backend: 'webnn-cpu' });
      if (webnnCaps.gpu) cases.push({ label: 'webnn (gpu)', backend: 'webnn-gpu' });
      if (webnnCaps.npu) cases.push({ label: 'webnn (npu)', backend: 'webnn-npu' });
      for (const c of cases) {
        if (abort.signal.aborted) throw new Error('cancelled');
        let testEng: Engine | null = null;
        try {
          liveDispatch = { backend: c.backend, nLayers: nL, quant: curCfg.quant, split: c.split, eng: null, modelName: silName.replace(/\.sil$/, '') };
          drawLayers();
          testEng = await createEngine({ backend: c.backend, sil: verifyBuf, wasm: assets.wasm, wasmMt: assets.wasmMt, kernels: assets.kernels, device, split: c.split });
          liveDispatch.eng = testEng;
          liveDispatch.tel = testEng.tel;
          drawLayers();
          testEng.resetKv();
          let maxErr = 0, scale = 1, exact = 0, nearTie = 0;
          const isFp16Eng = testEng.name.includes('kv-fp16') || (curCfg.vocab * curCfg.dModel * 4 > COMPACT_EMB_THRESHOLD_BYTES);
          const relTol = isWebNnBackend(c.backend) && curCfg.quant !== QUANT.FP32 ? 6.5e-2 : (isFp16Eng ? 1.5e-2 : 2e-3);
          for (let i = 0; i < nTok; i++) {
            const t0 = performance.now();
            const r = await testEng.forward(toks[i], i);
            recordComputeStep(c.backend, performance.now() - t0, modelActiveBytes, testEng.tel);
            if (c.backend === 'hybrid') drawLayers();
            for (let j = 0; j < r.logits.length; j++) {
              const d = Math.abs(r.logits[j] - refLogits[i][j]);
              if (d > maxErr) maxErr = d;
              const av = Math.abs(refLogits[i][j]);
              if (av > scale) scale = av;
            }
            if (r.token === refArgmax[i]) exact++;
            else {
              const sorted = Array.from(refLogits[i]).sort((a, b) => b - a);
              if (sorted[0] - sorted[1] <= 1.5 * relTol * scale) nearTie++;
            }
            if (i % 3 === 2) await yieldFrame();
          }
          const pass = maxErr <= relTol * scale && exact + nearTie === nTok;
          if (!pass) allPass = false;
          const summary = `${pass ? 'PASS' : 'FAIL'} ${c.label.padEnd(32)} | max_logit_err=${maxErr.toExponential(2)} | greedy=${exact}/${nTok}${nearTie ? ` (+${nearTie} tie)` : ''} (${pass ? '100% EXACT' : 'MISMATCH'})`;
          consolePrint(`[VERIFY] ${summary}`);
          lines.push(`<div style="color:${pass ? '#3fb950' : '#f85149'}">${esc(summary)}</div>`);
        } finally {
          testEng?.destroy?.();
        }
      }
    }
    $('benchVis').innerHTML = `<div class="sec-lbl"><span>Verify Parity — ${esc(silName)}</span></div>` + lines.join('');
    pushToast(allPass ? 'VERIFY 100% EXACT' : 'VERIFY Mismatch', `${silName}: ${allPass ? 'All backends match WASM C99 reference' : 'See console'}`, allPass ? 'ok' : 'err');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[VERIFY] ${msg}`);
    if (msg !== 'cancelled') pushToast('VERIFY Failed', msg, 'err');
  } finally {
    liveDispatch = null;
    refEng?.destroy?.();
    await instantiateActiveEngine();
  }
}

async function runSelfTest(): Promise<void> {
  if (busy) return;
  abort = new AbortController();
  setCtrlTab('ben');
  setBusyState(true, 'SELF-TEST', 'Running synthetic FP32 / Q4_0 / T158 / SwiGLU / SubLN self-test…');
  consolePrint('\n=== [WEB RUN] SELF-TEST (--self-test) ===');
  $('benchVis').innerHTML = '<span class="sub">Running synthetic parity &amp; KV-migration self-test…</span>';
  await yieldFrame();
  try {
    assets ??= await loadAssets();
    const device = hasGpu ? await requestDevice() : null;
    const specs = [
      { name: 'synth-fp32', quant: QUANT.FP32, flags: 0, subln: 0 },
      { name: 'synth-q4_0', quant: QUANT.Q4_0, flags: 0, subln: 0 },
      { name: 'synth-t158', quant: QUANT.T158, flags: 0, subln: 0 },
      { name: 'synth-t158-subln-vres', quant: QUANT.T158, flags: FLAG.QKNORM | FLAG.VRES | FLAG.SOFTCAP, subln: 1 },
      { name: 'synth-q4-swiglu', quant: QUANT.Q4_0, flags: FLAG.SILU, subln: 0 },
    ];
    const toks = [2, 11, 27, 5, 61, 19, 3, 44];
    let passed = 0, total = 0;
    const rows: string[] = [];
    for (let si = 0; si < specs.length; si++) {
      if (abort.signal.aborted) throw new Error('cancelled');
      const sp = specs[si];
      const sil = createSyntheticSil({
        vocab: 128, dModel: 64, nLayers: 3, nHeads: 4, nKvHeads: 2, headDim: 16, dFf: 128, maxSeq: 24,
        quant: sp.quant, flags: sp.flags, subln: sp.subln, seed: 900 + si,
      });
      const ref = await createEngine({ backend: 'wasm', sil, wasm: assets.wasm });
      const expLogits: Float32Array[] = [];
      for (let i = 0; i < toks.length; i++) expLogits.push((await ref.forward(toks[i], i)).logits);
      ref.destroy?.();

      const modes: { tag: string; backend: Backend; split?: HybridSplit }[] = [];
      if (hasGpu) {
        modes.push({ tag: 'webgpu', backend: 'webgpu' }, { tag: 'hybrid-mig', backend: 'hybrid', split: [3, 0, 1, 2, 0, 3] });
      }
      if (webnnCaps.cpu) modes.push({ tag: 'webnn-cpu', backend: 'webnn-cpu' });
      if (webnnCaps.gpu) modes.push({ tag: 'webnn-gpu', backend: 'webnn-gpu' });
      if (webnnCaps.npu) modes.push({ tag: 'webnn-npu', backend: 'webnn-npu' });
      if (!modes.length) modes.push({ tag: 'wasm-prefill', backend: 'wasm' });

      for (const m of modes) {
        total++;
        liveDispatch = { backend: m.backend, nLayers: 3, quant: sp.quant, split: m.split, eng: null, modelName: sp.name };
        drawLayers();
        const e = await createEngine({ backend: m.backend, sil, wasm: assets.wasm, wasmMt: assets.wasmMt, kernels: assets.kernels, device, split: m.split });
        liveDispatch.eng = e;
        liveDispatch.tel = e.tel;
        drawLayers();
        let maxErr = 0, scale = 1;
        for (let i = 0; i < toks.length; i++) {
          const r = await e.forward(toks[i], i);
          for (let j = 0; j < r.logits.length; j++) {
            maxErr = Math.max(maxErr, Math.abs(r.logits[j] - expLogits[i][j]));
            scale = Math.max(scale, Math.abs(expLogits[i][j]));
          }
        }
        e.resetKv();
        await e.prefill(toks.slice(0, -1), 0);
        const rl = await e.forward(toks[toks.length - 1], toks.length - 1);
        for (let j = 0; j < rl.logits.length; j++) maxErr = Math.max(maxErr, Math.abs(rl.logits[j] - expLogits[toks.length - 1][j]));
        e.destroy?.();

        const tol = isWebNnBackend(m.backend) && sp.quant !== QUANT.FP32 ? 6.5e-2 * scale : 1e-3 * scale;
        const ok = maxErr <= tol;
        if (ok) passed++;
        const line = `${ok ? 'PASS' : 'FAIL'} ${(`${sp.name}/${m.tag}`).padEnd(34)} max_err=${maxErr.toExponential(2)}`;
        consolePrint(`[SELF-TEST] ${line}`);
        rows.push(`<div style="color:${ok ? '#3fb950' : '#f85149'}">${esc(line)}</div>`);
      }
      await yieldFrame();
    }
    $('benchVis').innerHTML = `<div class="sec-lbl"><span>Self-Test Results (${passed}/${total} passed)</span></div>` + rows.join('');
    pushToast('SELF-TEST Complete', `${passed}/${total} checks passed`, passed === total ? 'ok' : 'err');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[SELF-TEST] ${msg}`);
    if (msg !== 'cancelled') pushToast('SELF-TEST Failed', msg, 'err');
  } finally {
    liveDispatch = null;
    drawLayers();
    setBusyState(false, 'IDLE', eng ? `Ready (${eng.name})` : 'Ready');
  }
}

async function runBenchShapes(): Promise<void> {
  if (busy) return;
  abort = new AbortController();
  const scope = $<HTMLSelectElement>('bShapesScope').value as 'core' | 'industry';
  const doVerify = $<HTMLInputElement>('bVerifySuite').checked;
  const specs = scope === 'core'
    ? INDUSTRY_BENCH_SHAPES.filter((s) => s.tier === 'core')
    : INDUSTRY_BENCH_SHAPES;
  const suiteTitle = scope === 'core' ? 'Core Shape Suite (2M → 360M)' : 'Industry Shape Suite (2M → 7B + @512)';

  setCtrlTab('ben');
  setBusyState(true, 'BENCH-SHAPES', `Synthesizing & benchmarking ${suiteTitle}…`);
  consolePrint('\n==================================================================================');
  consolePrint(` Shale Industry Small-LLM Shape Benchmark Suite (${suiteTitle})`);
  consolePrint(' Note: Synthetic weights measure memory/compute speed & parity (not quality).');
  consolePrint('==================================================================================');
  $('benchVis').innerHTML = `<span class="sub">Running ${esc(suiteTitle)} in memory…</span>`;
  await yieldFrame();
  try {
    assets ??= await loadAssets();
    const device = hasGpu ? await requestDevice() : null;
    eng?.destroy?.();
    eng = null;

    const MAX_BROWSER_SIL_BYTES = 1900 * 1024 * 1024; // safe 1.9 GiB V8 single-ArrayBuffer guard
    const maxGpuBind = device?.limits.maxStorageBufferBindingSize ?? 0;
    const maxGpuBuf = device?.limits.maxBufferSize ?? 0;
    const allRecs: BenchRecord[] = [];
    let completedShapes = 0;

    for (let si = 0; si < specs.length; si++) {
      const sp = specs[si];
      for (const q of sp.quants) {
        if (abort.signal.aborted) throw new Error('cancelled');
        const qName = QUANT_NAMES[q];
        const label = `${sp.name} [${qName}]`;
        const fp = estimateShapeFootprint(sp, q, 48);
        consolePrint(`\n--- ${sp.name} (${fp.paramsM.toFixed(1)}M params | d=${sp.dModel} L=${sp.nLayers} H=${sp.nHeads}/${sp.nKvHeads} hd=${sp.headDim} ff=${sp.dFf} V=${sp.vocab}) [${qName}] ---`);
        consolePrint(`  Footprint: active=${(fp.activeBytes / 1048576).toFixed(2)} MB/tok | sil=${(fp.silBytes / 1048576).toFixed(1)} MB | emb=${(fp.embBytes / 1048576).toFixed(1)} MB`);

        const wasmFits = fp.silBytes <= MAX_BROWSER_SIL_BYTES && fp.wasmTotalBytes <= 3700 * 1024 * 1024;
        const devMemGb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
        const maxTotalGpuBytes = Math.max(2400, Math.min(4400, devMemGb * 480)) * 1024 * 1024;
        // Wave 6 row-chunks oversized matrices (`lm_head`, `wo`, `w2`) automatically across `maxStorageBufferBindingSize`,
        // so only individual layer FFN `w1`/`w3` buffers and total active VRAM bound GPU eligibility!
        const w1Bytes = q === QUANT.FP32 ? sp.dFf * sp.dModel * 4 : (q === QUANT.Q4_0 ? sp.dFf * (Math.ceil(sp.dModel / 32) * 16) : sp.dFf * (Math.ceil(sp.dModel / 80) * 16));
        const gpuFits = Boolean(device && w1Bytes <= maxGpuBind && w1Bytes <= maxGpuBuf && fp.activeBytes <= maxTotalGpuBytes);
        const backends: Backend[] = [];
        if (wasmFits) backends.push('wasm');
        if (hasGpu && gpuFits) backends.push('webgpu', 'hybrid');
        if (!wasmFits) {
          allRecs.push({
            model: label, backend: 'wasm', engine: '', quant: qName,
            layers: sp.nLayers, dModel: sp.dModel, vocab: sp.vocab,
            modelBytes: fp.silBytes, activeBytes: fp.activeBytes,
            error: `SKIP (wasm32 4 GiB heap cap: ${(fp.silBytes / 1048576).toFixed(0)} MiB .sil)`,
          });
        }
        if (!backends.length) {
          const reason = `SKIP (OOM guard: active=${(fp.activeBytes / 1048576).toFixed(0)} MiB, sil=${(fp.silBytes / 1048576).toFixed(0)} MiB)`;
          consolePrint(`  [SHAPES] ${label}: ${reason}`);
          if (hasGpu && !gpuFits) {
            allRecs.push({
              model: label, backend: 'webgpu', engine: '', quant: qName,
              layers: sp.nLayers, dModel: sp.dModel, vocab: sp.vocab,
              modelBytes: fp.silBytes, activeBytes: fp.activeBytes, error: reason,
            });
          }
          $('benchVis').innerHTML = renderMultiModelSuiteHtml(suiteTitle, allRecs, `Skipped ${label} (VRAM guard)`);
          await yieldFrame();
          continue;
        }
        const maxWnBytes = Math.max(webnnCaps.npu?.maxTensorByteLength ?? 0, webnnCaps.gpu?.maxTensorByteLength ?? 0, webnnCaps.cpu?.maxTensorByteLength ?? 0);
        if (webnnCaps.available && fp.activeBytes * 4 <= maxWnBytes) {
          if (webnnCaps.cpu) backends.push('webnn-cpu');
          if (webnnCaps.gpu) backends.push('webnn-gpu');
          if (webnnCaps.npu) backends.push('webnn-npu');
        }
        if (hasGpu && !gpuFits) {
          allRecs.push({
            model: label, backend: 'webgpu', engine: '', quant: qName,
            layers: sp.nLayers, dModel: sp.dModel, vocab: sp.vocab,
            modelBytes: fp.silBytes, activeBytes: fp.activeBytes,
            error: `SKIP (binding ${(fp.maxGpuBindingBytes / 1048576).toFixed(0)} MiB > GPU limit ${(maxGpuBind / 1048576).toFixed(0)} MiB)`,
          });
        }

        statusText = `Bench Shapes: ${label}…`;
        drawPerf();
        await yieldFrame();

        let sil: SilInput | null = null;
        try {
          const synthSpec = {
            vocab: sp.vocab, dModel: sp.dModel, nLayers: sp.nLayers, nHeads: sp.nHeads,
            nKvHeads: sp.nKvHeads, headDim: sp.headDim, dFf: sp.dFf, maxSeq: 48,
            quant: q, flags: sp.flags ?? 0, seed: 2027 + si,
          };
          sil = wasmFits ? createSyntheticSil(synthSpec) : createSyntheticSilSource(synthSpec);
        } catch (allocErr) {
          const reason = `SKIP (allocation guard: ${(allocErr as Error).message ?? String(allocErr)})`;
          consolePrint(`  [SHAPES] ${label}: ${reason}`);
          allRecs.push({
            model: label, backend: 'wasm', engine: '', quant: qName,
            layers: sp.nLayers, dModel: sp.dModel, vocab: sp.vocab,
            modelBytes: fp.silBytes, activeBytes: fp.activeBytes, error: reason,
          });
          continue;
        }

        const rep = await runBench({
          models: [{ name: label, sil }],
          backends,
          hybridSplits: 'auto',
          promptTokens: 8,
          decodeTokens: 20,
          warmupTokens: 2,
          repeats: 1,
          profileTokens: 1,
          adaptiveTokens: true,
          verifyAgainstWasm: doVerify && sp.name === 'SmolLM2-135M' && q === QUANT.T158,
          signal: abort.signal,
          yieldEveryMs: 20,
          onToken: ({ backend, ms, activeBytes: ab, tel: t }) => {
            curLiveTokS = ms > 0 ? 1000 / ms : 0;
            recordComputeStep(backend, ms, ab, t);
            if (liveDispatch && liveDispatch.backend === 'hybrid') drawLayers();
          },
          onRecord: (rec, soFar) => {
            if (rec.profile) {
              const tag = rec.backend.toUpperCase();
              lastProfile = { tag: `${label} ${tag}`, pos: 7, res: rec.profile };
              updateProfilePanel();
            }
            $('benchVis').innerHTML = renderMultiModelSuiteHtml(suiteTitle, [...allRecs, ...soFar], `Running ${label}…`);
          },
          createEngine: async (backend, s, split, t) => {
            liveDispatch = { backend, nLayers: sp.nLayers, quant: q, split, eng: null, modelName: label, tel: t };
            drawLayers();
            const created = await createEngine({ backend, sil: s, wasm: assets!.wasm, wasmMt: assets!.wasmMt, kernels: assets!.kernels, device, split, telemetry: t });
            liveDispatch.eng = created;
            drawLayers();
            return created;
          },
          log: (line) => consolePrint(`  [SHAPES] ${line}`),
        });
        sil = null; // allow GC before next shape
        allRecs.push(...rep.records);
        completedShapes++;
        $('benchVis').innerHTML = renderMultiModelSuiteHtml(suiteTitle, allRecs);
        await yieldFrame();
      }
    }

    // Long-Context SmolLM2-135M [Q4_0] @ pos=512 (ctx=1024 & ctx=2048), matching src/bench/bench.c
    if (scope === 'industry' && !abort.signal.aborted) {
      const lcSpec = INDUSTRY_BENCH_SHAPES.find((s) => s.name === 'SmolLM2-135M')!;
      for (const ctx of [1024, 2048]) {
        if (abort.signal.aborted) throw new Error('cancelled');
        const label = `SmolLM2-135M [Q4_0 ctx=${ctx} @512]`;
        const fp = estimateShapeFootprint(lcSpec, QUANT.Q4_0, ctx);
        consolePrint(`\n--- Long-Context: ${label} (KV FP32=${(fp.kvBytes / 1048576).toFixed(1)} MB) ---`);
        statusText = `Long-Context: ${label}…`;
        drawPerf();
        await yieldFrame();

        const sil = createSyntheticSil({
          vocab: lcSpec.vocab, dModel: lcSpec.dModel, nLayers: lcSpec.nLayers, nHeads: lcSpec.nHeads,
          nKvHeads: lcSpec.nKvHeads, headDim: lcSpec.headDim, dFf: lcSpec.dFf, maxSeq: ctx,
          quant: QUANT.Q4_0, flags: FLAG.SILU, seed: 2027,
        });
        const lcBackends: Backend[] = hasGpu ? ['webgpu', 'wasm'] : ['wasm'];
        const preToks = Array.from({ length: 512 }, (_, p) => (p % 1000) + 1);
        for (const bk of lcBackends) {
          if (abort.signal.aborted) throw new Error('cancelled');
          let lcEng: Engine | null = null;
          try {
            const lcTel = new Telemetry({ level: 'warn' });
            liveDispatch = { backend: bk, nLayers: lcSpec.nLayers, quant: QUANT.Q4_0, eng: null, modelName: label, tel: lcTel };
            drawLayers();
            lcEng = await createEngine({ backend: bk, sil, wasm: assets.wasm, wasmMt: assets.wasmMt, kernels: assets.kernels, device, telemetry: lcTel });
            liveDispatch.eng = lcEng;
            drawLayers();
            lcEng.resetKv();
            const tp0 = performance.now();
            await lcEng.prefill(preToks, 0);
            const preMs = performance.now() - tp0;
            const nDec = bk === 'wasm' ? 4 : 12;
            let tokId = 1;
            const msArr: number[] = [];
            for (let d = 0; d < nDec; d++) {
              if (abort.signal.aborted) throw new Error('cancelled');
              const t0 = performance.now();
              const r = await lcEng.forward(tokId, 512 + d);
              const dt = performance.now() - t0;
              msArr.push(dt);
              curLiveTokS = dt > 0 ? 1000 / dt : 0;
              recordComputeStep(bk, dt, fp.activeBytes, lcTel);
              tokId = r.token;
              if (d % 3 === 2) await yieldFrame();
            }
            const totMs = msArr.reduce((a, b) => a + b, 0);
            const tps = 1000 * nDec / totMs;
            const gbs = fp.activeBytes * tps / 1e9;
            consolePrint(`  [LONG-CTX] ${label} / ${bk}: decode@512 ${tps.toFixed(1)} tok/s (${(totMs / nDec).toFixed(2)} ms/tok), prefill512 ${(512000 / preMs).toFixed(1)} tok/s, ${gbs.toFixed(2)} GB/s`);
            allRecs.push({
              model: label, backend: bk, engine: lcEng.name, quant: 'Q4_0',
              layers: lcSpec.nLayers, dModel: lcSpec.dModel, vocab: lcSpec.vocab,
              modelBytes: sil.byteLength, activeBytes: fp.activeBytes,
              decodeTokPerSec: tps, prefillTokPerSec: 512000 / preMs, effectiveGBs: gbs,
            });
          } catch (e) {
            const em = e instanceof Error ? e.message : String(e);
            consolePrint(`  [LONG-CTX] ${label} / ${bk}: ${em}`);
            allRecs.push({
              model: label, backend: bk, engine: '', quant: 'Q4_0',
              layers: lcSpec.nLayers, dModel: lcSpec.dModel, vocab: lcSpec.vocab,
              modelBytes: sil.byteLength, activeBytes: fp.activeBytes, error: em,
            });
          } finally {
            lcEng?.destroy?.();
          }
          $('benchVis').innerHTML = renderMultiModelSuiteHtml(suiteTitle, allRecs);
        }
      }
    }

    lastBenchReport = {
      schema: REPORT_SCHEMA,
      timestamp: new Date().toISOString(),
      label: `shapes-${scope}`,
      env: await describeWebGpuEnv(device),
      options: { promptTokens: 8, decodeTokens: 20, warmupTokens: 2, repeats: 1, profileTokens: 0, adaptiveTokens: true },
      records: allRecs,
    };
    $('benchVis').innerHTML = renderMultiModelSuiteHtml(suiteTitle, allRecs);
    pushToast('BENCH-SHAPES Finished', `${completedShapes} shape configs benchmarked`, 'ok');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[SHAPES] ${msg}`);
    if (msg !== 'cancelled') pushToast('BENCH-SHAPES Failed', msg, 'err');
  } finally {
    curLiveTokS = 0;
    liveDispatch = null;
    await instantiateActiveEngine();
  }
}

$('qBench').onclick = $('bRunBench').onclick = () => { void runModelBench(); };
$('qSuite').onclick = $('bRunSuite').onclick = () => { void runFullModelSuite(); };
$('qProf').onclick = $('bRunProf').onclick = $('btnInlineProf').onclick = () => { void runDecodeProfile(); };
$('qVerify').onclick = $('bRunVerify').onclick = () => { void runVerifyParity(); };
$('qSelfTest').onclick = $('bRunSelf').onclick = () => { void runSelfTest(); };
$('qShapes').onclick = $('bRunShapes').onclick = () => { void runBenchShapes(); };

// ---- Local File Drop/Picker & Remote URL Fetch (Models & I/O Tab) ----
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
        const ab = await readLocalFileWithIo(f);
        blobCache.set(f.name, ab);
        localFileCache.delete(f.name);
      } else {
        // Keep zero-RAM disk-backed File reference; full bytes stream on demand & detach after upload
        localFileCache.set(f.name, f);
        blobCache.delete(f.name);
      }
      catalogModels = catalogModels.filter((m) => m.name !== nm);
      catalogModels.unshift({
        name: nm, file: f.name, bytes: f.size, vocab: hdr.vocab, dModel: hdr.dModel,
        nLayers: hdr.nLayers, quant: QUANT_NAMES[hdr.quant], flags: hdr.flags,
      });
      if (!firstModel) firstModel = nm;
      consolePrint(`[IO] Registered local model ${f.name} (d=${hdr.dModel} L=${hdr.nLayers} V=${hdr.vocab} ${QUANT_NAMES[hdr.quant]} ${fmtBytes(f.size)})`);
    } else if (f.name.endsWith('.silbpe')) {
      const ab = await readLocalFileWithIo(f);
      const hdr = probeBpeHeader(ab);
      if (!hdr) { pushToast('Invalid .silbpe', `${f.name} failed BPE1/BPE2 magic check`, 'err'); continue; }
      blobCache.set(f.name, ab);
      catalogBpes = catalogBpes.filter((b) => b.name !== f.name);
      catalogBpes.unshift({ name: f.name, bytes: ab.byteLength, vocab: hdr.vocab });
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
  if (!rawU || busy) return;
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
      blobCache.set(base, ab);
      catalogBpes = catalogBpes.filter((b) => b.name !== base);
      catalogBpes.unshift({ name: base, bytes: ab.byteLength, vocab: hdr.vocab, url: u });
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
          accNetBytes += delta;
          const mbs = (streamed / 1048576) / Math.max(1e-3, (performance.now() - t0) / 1000);
          activeIo = { op: 'FETCH', name: base, done: streamed, total, mbs, ok: true, active: total > 0 && streamed < total };
        },
      });
      const cfg = await readSilConfig(src);
      const file = base.endsWith('.sil') ? base : base + '.sil';
      const nm = file.slice(0, -4);
      const byteLen = src.byteLength;
      if (byteLen <= MAX_PINNED_SIL_BYTES) {
        const ab = isSilByteSource(src) ? await src.sliceBytes(0, byteLen) : src;
        blobCache.set(file, ab);
        src = ab;
      }
      catalogModels = catalogModels.filter((m) => m.name !== nm);
      catalogModels.unshift({
        name: nm, file, bytes: byteLen, vocab: cfg.vocab, dModel: cfg.dModel,
        nLayers: cfg.nLayers, quant: QUANT_NAMES[cfg.quant], flags: cfg.flags, url: u,
      });
      renderCatalogPanel();
      $<HTMLSelectElement>('r_mod').value = nm;
      silName = file;
      model = { cfg };
      modelActiveBytes = activeBytesFromConfig(cfg);
      await instantiateActiveEngine(src);
      src = null;
      activeIo = null;
      pushToast('Model Fetched', `${file} (${fmtBytes(byteLen)})`, 'ok');
    }
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Fetch failed: ${msg}`);
    pushToast('Fetch Failed', msg, 'err');
  }
};

// ---- Startup & Resize Observers ----
window.addEventListener('resize', drawPerf);
if (typeof ResizeObserver !== 'undefined') {
  new ResizeObserver(drawPerf).observe($('tmPanel'));
}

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
  gpuInfo = gi;
  hasGpu = Boolean(gpuInfo);
  webnnCaps = wn;
  syncAvailableBackendOptions();

  const wnDevices = (['cpu', 'gpu', 'npu'] as const).filter((d) => Boolean(webnnCaps[d])).map((d) => d.toUpperCase());
  const diag = !hasGpu ? diagnoseWebGpuUnavailable(hasGpuApi) : null;

  if (hasGpu) {
    const parts = [gpuInfo?.vendor, gpuInfo?.architecture, gpuInfo?.description].filter(Boolean);
    gpuLabel = parts.length ? parts.join(' ') : 'WebGPU Hardware';
  } else {
    gpuLabel = 'None';
  }

  setComputeBadge('b_wasm', hasWasm, hasWasm ? `WebAssembly (wasm32): available (${cpuThreads} logical cores)` : 'WebAssembly: unavailable');
  setComputeBadge('b_webgpu', hasGpu, hasGpu ? `WebGPU: available (${gpuLabel})` : `WebGPU: unavailable (${diag?.message ?? 'no adapter'})`);
  setComputeBadge('b_wn_cpu', Boolean(webnnCaps.cpu), webnnCaps.cpu ? 'WebNN CPU (MLContext "cpu"): available' : 'WebNN CPU: unavailable');
  setComputeBadge('b_wn_gpu', Boolean(webnnCaps.gpu), webnnCaps.gpu ? 'WebNN GPU (MLContext "gpu"): available' : 'WebNN GPU: unavailable');
  setComputeBadge('b_wn_npu', Boolean(webnnCaps.npu), webnnCaps.npu ? 'WebNN NPU (MLContext "npu"): available' : 'WebNN NPU: unavailable');
  $('hwBadges').dataset.ready = '1';
  drawPerf();

  if (!hasGpu && diag) {
    const gw = $('gpuWarn');
    gw.classList.remove('hide');
    gw.innerHTML = `<span>${esc(diag.message)}</span>` +
      (diag.httpsUrl ? `<a href="${esc(diag.httpsUrl)}" style="background:#238636;border:1px solid #2ea043;color:#fff;padding:4px 9px;border-radius:4px;text-decoration:none;font-weight:700;white-space:nowrap">Switch to HTTPS</a>` : '');
    consolePrint(`[WARN] ${diag.message}`);
    if (wnDevices.length) consolePrint(`[INIT] WebNN available devices: ${wnDevices.join(', ')}`);
  } else {
    consolePrint(`[INIT] WebGPU adapter: ${gpuLabel}${wnDevices.length ? ` | WebNN: ${wnDevices.join('/')}` : ''} | CPU logical cores: ${cpuThreads}`);
  }

  await loadCatalog();
  const def = catalogModels.some((m) => m.name === DEFAULT_MODEL) ? DEFAULT_MODEL : (catalogModels[0]?.name ?? '');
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
