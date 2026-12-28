// Shared DOM helpers, catalog types, mutable runtime state, and utilization tracking for the Shale Web UI.
import { Telemetry } from '../../runtime/web_telemetry.js';
import type { WebGpuInfo } from '../../backends/webgpu/webgpu_device.js';
import type { WebNnCapabilities } from '../../backends/webnn/webnn_device.js';
import type { Backend, Engine, HybridSplit, ProfileResult } from '../../backends/web_backend.js';
import type { SilConfig } from '../../core/web_silicon_format.js';
import type { Assets } from './web_host.js';
import type { WebTokenizer } from '../../backends/wasm/wasm_tokenizer.js';
import type { BenchReport } from '../../bench/web_bench.js';

export const $ = <T extends HTMLElement = HTMLElement>(id: string): T => document.getElementById(id) as T;
export const yieldFrame = (): Promise<void> => new Promise((r) => setTimeout(r, 0));
export const fmtBytes = (n: number): string => (n >= 1048576 ? (n / 1048576).toFixed(1) + ' MB' : (n / 1024).toFixed(1) + ' KB');
export const esc = (s: string): string => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export interface ModelMeta {
  name: string; file: string; bytes: number;
  vocab?: number; dModel?: number; nLayers?: number; quant?: string; flags?: number;
  url?: string;
}
export interface BpeMeta {
  name: string; bytes: number; vocab: number; url?: string;
}
export interface IoTransfer {
  op: 'FETCH' | 'LOCAL' | 'LOAD';
  name: string;
  done: number;
  total: number;
  mbs: number;
  ok: boolean;
  active: boolean;
}
export type MetricKey = 'cpu' | 'mem' | 'gpu' | 'npu' | 'net' | 'eng';

export interface LiveDispatchState {
  backend: Backend;
  nLayers: number;
  quant?: number;
  split?: HybridSplit;
  eng?: Engine | null;
  modelName?: string;
  tel?: Telemetry;
}

export interface DispatchSummary {
  backend: Backend;
  cpuLayers: number;
  gpuLayers: number;
  npuLayers: number;
  totalLayers: number;
  label: string;
  headerLabel: string;
}

export const DEFAULT_MODEL = 'shale_13m_15k_best_t158';
export const KNOWN_MODELS: ModelMeta[] = [
  { name: 'shale_2m_8k_muon_best_t158', file: 'shale_2m_8k_muon_best_t158.sil', bytes: 3013824, vocab: 4096, dModel: 160, nLayers: 4, quant: 'T158' },
  { name: 'shale_13m_15k_best_t158', file: 'shale_13m_15k_best_t158.sil', bytes: 7935040, vocab: 4096, dModel: 320, nLayers: 10, quant: 'T158' },
  { name: 'shale_13m_organic_v3_8k_qat_t158', file: 'shale_13m_organic_v3_8k_qat_t158.sil', bytes: 13448256, vocab: 8192, dModel: 320, nLayers: 10, quant: 'T158' },
  { name: 'shale_13m_organic_v3_8k_sft_t158', file: 'shale_13m_organic_v3_8k_sft_t158.sil', bytes: 13448256, vocab: 8192, dModel: 320, nLayers: 10, quant: 'T158' },
  { name: 'shale_25m_organic_v3_t158', file: 'shale_25m_organic_v3_t158.sil', bytes: 13388096, vocab: 4096, dModel: 448, nLayers: 12, quant: 'T158' },
  { name: 'shale_25m_organic_v3_sft_t158', file: 'shale_25m_organic_v3_sft_t158.sil', bytes: 13388096, vocab: 4096, dModel: 448, nLayers: 12, quant: 'T158' },
];
export const KNOWN_BPES: BpeMeta[] = [
  { name: 'tokenizer.silbpe', bytes: 15368, vocab: 4096 },
  { name: 'tokenizer_organic.silbpe', bytes: 15368, vocab: 4096 },
  { name: 'tokenizer_organic_v3_8k.silbpe', bytes: 31752, vocab: 8192 },
];

/** Release raw `.sil` ArrayBuffer after engine upload above 64 MiB so large models stay single-residency. */
export const MAX_PINNED_SIL_BYTES = 64 * 1024 * 1024;
export const HIST_N = 60;
export const ALL_METRICS: readonly MetricKey[] = ['cpu', 'mem', 'gpu', 'npu', 'net', 'eng'];
export const hasGpuApi = typeof navigator !== 'undefined' && !!navigator.gpu;
export const cpuThreads = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
export const displayThreads = Math.max(2, Math.min(16, cpuThreads));

export const tel = new Telemetry({ level: 'info' });

export const app = {
  hasGpu: hasGpuApi,
  gpuInfo: null as WebGpuInfo | null,
  gpuLabel: hasGpuApi ? 'WebGPU Compute' : 'None',
  webnnCaps: { available: false, cpu: null, gpu: null, npu: null } as WebNnCapabilities,
  selMetric: 'eng' as MetricKey,
  liveDispatch: null as LiveDispatchState | null,

  catalogModels: [] as ModelMeta[],
  catalogBpes: [] as BpeMeta[],
  blobCache: new Map<string, ArrayBuffer>(),
  localFileCache: new Map<string, File>(),

  assets: null as Assets | null,
  silName: '',
  silBuf: null as ArrayBuffer | null,
  model: null as { cfg: SilConfig } | null,
  modelActiveBytes: 0,
  eng: null as Engine | null,
  bpeName: '',
  tok: null as WebTokenizer | null,

  activeJob: 'IDLE',
  statusText: 'Initializing…',
  busy: false,
  abort: null as AbortController | null,
  transcript: '',

  lastDecodeTokS: 0,
  lastPrefillTokS: 0,
  curLiveTokS: 0,
  genTokensTotal: 0,
  lastProfile: null as { tag: string; pos: number; res: ProfileResult } | null,
  lastBenchReport: null as BenchReport | null,

  activeIo: null as IoTransfer | null,
  ioHistory: [] as IoTransfer[],

  logSeq: 0,
  logBuf: '',

  bwPeakGbps: 0,
  netPeakMbs: 0,
  netTotalMb: 0,
  accCpuMs: 0,
  accThreadMs: new Float64Array(displayThreads),
  accGpuMs: 0,
  accNpuMs: 0,
  accMemBytes: 0,
  accNetBytes: 0,
  lastTickMs: performance.now(),
  hist: {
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
  },
};

export function getInteractiveBackends(): { value: Backend; label: string }[] {
  const out: { value: Backend; label: string }[] = [];
  if (app.hasGpu) {
    out.push({ value: 'hybrid', label: 'hybrid' });
    out.push({ value: 'webgpu', label: 'webgpu' });
  }
  if (app.webnnCaps.cpu) out.push({ value: 'webnn-cpu', label: 'webnn (cpu)' });
  if (app.webnnCaps.gpu) out.push({ value: 'webnn-gpu', label: 'webnn (gpu)' });
  if (app.webnnCaps.npu) out.push({ value: 'webnn-npu', label: 'webnn (npu)' });
  out.push({ value: 'wasm', label: 'wasm' });
  return out;
}

export function getBenchBackends(): Backend[] {
  const out: Backend[] = ['wasm'];
  if (app.hasGpu) out.push('webgpu', 'hybrid');
  if (app.webnnCaps.cpu) out.push('webnn-cpu');
  if (app.webnnCaps.gpu) out.push('webnn-gpu');
  if (app.webnnCaps.npu) out.push('webnn-npu');
  return out;
}

export function syncAvailableBackendOptions(): void {
  const sel = $<HTMLSelectElement>('r_bk');
  const prev = sel.value as Backend;
  const avail = getInteractiveBackends();
  sel.innerHTML = avail.map((b) => `<option value="${b.value}">${esc(b.label)}</option>`).join('');
  sel.value = avail.some((b) => b.value === prev) ? prev : avail[0].value;
}

export function consolePrint(line: string): void {
  const logEl = $<HTMLPreElement>('logs');
  const autoScrEl = $<HTMLInputElement>('autoScr');
  app.logSeq++;
  app.logBuf += (app.logBuf ? '\n' : '') + line;
  if (app.logBuf.length > 180000) app.logBuf = app.logBuf.slice(-140000);
  logEl.textContent = app.logBuf;
  $('logInfo').textContent = `seq=${app.logSeq}`;
  if (autoScrEl.checked) logEl.scrollTop = logEl.scrollHeight;
}

export function pushToast(title: string, detail: string, kind: 'info' | 'ok' | 'err' = 'info'): void {
  const wrap = $('toastWrap');
  const el = document.createElement('div');
  el.className = `toast ${kind === 'ok' ? 'ok' : kind === 'err' ? 'err' : ''}`;
  el.innerHTML = `<div class="toast-t">${esc(title)}</div><div class="toast-d">${esc(detail)}</div>`;
  wrap.prepend(el);
  while (wrap.childElementCount > 3) wrap.lastElementChild?.remove();
  setTimeout(() => el.remove(), 4200);
}

export function pushSample(arr: number[], v: number): void {
  arr.push(Number.isFinite(v) ? v : 0);
  if (arr.length > HIST_N) arr.shift();
}

export function recordComputeSample(backend: Backend, sampleWallMs: number, streamedBytes: number, sampleTel?: Telemetry): void {
  const srcTel = sampleTel ?? tel;
  app.accMemBytes += streamedBytes;
  if (backend === 'wasm') {
    const onWorker = (srcTel.gauges.get('wasm.worker_active') ?? 0) === 1 && displayThreads >= 2;
    const poolT = Math.max(1, Number(srcTel.gauges.get('wasm.pool_threads') ?? 1));
    const sharesRaw = String(srcTel.gauges.get('wasm.thread_shares') ?? '');
    const shares = sharesRaw ? sharesRaw.split(',').map(Number).filter((v) => Number.isFinite(v) && v >= 0) : [];
    if (onWorker) {
      const rawWorkerMs = Math.min(sampleWallMs, Number(srcTel.gauges.get('wasm.worker_cpu_ms') ?? sampleWallMs * 0.94));
      const baseMs = rawWorkerMs > 0 ? rawWorkerMs : sampleWallMs * 0.94;
      const uiMs = Math.max(0.02, Math.min(sampleWallMs * 0.12, sampleWallMs - baseMs));
      app.accThreadMs[0] += uiMs;
      const nSlots = Math.max(1, Math.min(displayThreads - 1, poolT));
      const maxShare = shares.length > 0 ? Math.max(1e-6, ...shares) : 1;
      let totalWorkerCpu = 0;
      for (let w = 0; w < nSlots; w++) {
        const rel = shares.length > w ? (shares[w] / maxShare) : 1;
        const wMs = baseMs * Math.min(1, Math.max(0.05, rel));
        app.accThreadMs[1 + w] += wMs;
        totalWorkerCpu += wMs;
      }
      app.accCpuMs += totalWorkerCpu + uiMs;
    } else {
      app.accThreadMs[0] += sampleWallMs;
      app.accCpuMs += sampleWallMs;
    }
  } else if (backend === 'webgpu') {
    const hostMs = Math.min(0.18, sampleWallMs * 0.12);
    app.accGpuMs += Math.max(0, sampleWallMs - hostMs);
    app.accThreadMs[0] += hostMs;
    app.accCpuMs += hostMs;
  } else if (backend === 'webnn-npu') {
    const rawHost = Number(srcTel.gauges.get('webnn.host_cpu_ms') ?? Math.min(0.20, sampleWallMs * 0.08));
    const hostMs = Math.max(0.01, Math.min(sampleWallMs, rawHost));
    const devMs = Number(srcTel.gauges.get('webnn.device_ms') ?? Math.max(0, sampleWallMs - hostMs));
    app.accNpuMs += Math.max(0, Math.min(sampleWallMs, devMs));
    app.accThreadMs[0] += hostMs;
    app.accCpuMs += hostMs;
  } else if (backend === 'webnn-gpu') {
    const rawHost = Number(srcTel.gauges.get('webnn.host_cpu_ms') ?? Math.min(0.20, sampleWallMs * 0.08));
    const hostMs = Math.max(0.01, Math.min(sampleWallMs, rawHost));
    const devMs = Number(srcTel.gauges.get('webnn.device_ms') ?? Math.max(0, sampleWallMs - hostMs));
    app.accGpuMs += Math.max(0, Math.min(sampleWallMs, devMs));
    app.accThreadMs[0] += hostMs;
    app.accCpuMs += hostMs;
  } else if (backend === 'webnn-cpu') {
    const rawHost = Number(srcTel.gauges.get('webnn.host_cpu_ms') ?? Math.min(0.20, sampleWallMs * 0.10));
    const hostMs = Math.max(0.01, Math.min(sampleWallMs, rawHost));
    const devMs = Math.max(0, Math.min(sampleWallMs, Number(srcTel.gauges.get('webnn.device_ms') ?? (sampleWallMs - hostMs))));
    app.accThreadMs[0] += hostMs;
    const nWorkers = Math.max(1, Math.min(displayThreads - 1, 4));
    if (displayThreads >= 2 && devMs > 0) {
      for (let w = 1; w <= nWorkers; w++) app.accThreadMs[w] += devMs / nWorkers;
    } else {
      app.accThreadMs[0] += devMs;
    }
    app.accCpuMs += hostMs + devMs;
  } else {
    const sp = srcTel.gauges.get('hybrid.split');
    const nL = app.liveDispatch?.nLayers ?? app.model?.cfg.nLayers ?? 1;
    if (sp === 0) {
      app.accThreadMs[0] += sampleWallMs;
      app.accCpuMs += sampleWallMs;
    } else if (sp === nL) {
      const hostMs = Math.min(0.18, sampleWallMs * 0.12);
      app.accGpuMs += Math.max(0, sampleWallMs - hostMs);
      app.accThreadMs[0] += hostMs;
      app.accCpuMs += hostMs;
    } else {
      const g = srcTel.phases.get('hybrid.gpu')?.last ?? sampleWallMs * 0.5;
      const c = (srcTel.phases.get('hybrid.cpu_layers')?.last ?? 0) + (srcTel.phases.get('hybrid.cpu_head')?.last ?? 0);
      if (g + c > 0) {
        app.accGpuMs += g;
        app.accThreadMs[0] += c;
        app.accCpuMs += c;
      } else {
        app.accGpuMs += sampleWallMs * 0.5;
        app.accThreadMs[0] += sampleWallMs * 0.5;
        app.accCpuMs += sampleWallMs * 0.5;
      }
    }
  }
}

export function currentMemoryMb(): {
  totalMb: number; wasmMb: number; gpuMb: number; webnnMb: number;
  webnnCpuMb: number; webnnGpuMb: number; webnnNpuMb: number; hostEmbMb: number;
} {
  const activeTel = app.liveDispatch?.tel ?? tel;
  const g = (activeTel.gauges.get('gpu.buffer_bytes') as number | undefined) ?? 0;
  const w = (activeTel.gauges.get('wasm.memory_bytes') as number | undefined) ?? 0;
  const n = (activeTel.gauges.get('webnn.buffer_bytes') as number | undefined) ?? 0;
  const wnDev = (activeTel.gauges.get('webnn.device_type') as string | undefined)
    || (app.liveDispatch?.backend && app.liveDispatch.backend.startsWith('webnn-')
      ? app.liveDispatch.backend.replace('webnn-', '')
      : '');
  const e = (g > 0 || n > 0) ? ((activeTel.gauges.get('host.emb_bytes') as number | undefined) ?? 0) : 0;
  const gpuMb = g / 1048576;
  const wasmMb = w / 1048576;
  const webnnMb = n / 1048576;
  return {
    totalMb: gpuMb + wasmMb + webnnMb,
    wasmMb,
    gpuMb,
    webnnMb,
    webnnCpuMb: wnDev === 'cpu' ? webnnMb : 0,
    webnnGpuMb: wnDev === 'gpu' ? webnnMb : 0,
    webnnNpuMb: wnDev === 'npu' ? webnnMb : 0,
    hostEmbMb: e / 1048576,
  };
}
