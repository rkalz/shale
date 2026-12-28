// Calibration, KV migration, pipelined prefill, and prefill dispatch helpers for HybridEngine.
import type { SilConfig, SilInput } from '../../core/web_silicon_format.js';
import { WasmEngine } from '../wasm/wasm_host.js';
import type { WebGpuEngine } from '../webgpu/webgpu_engine.js';
import type { Telemetry } from '../../runtime/web_telemetry.js';
import { trimmedMean, type HybridResidency, type LoadBalancer } from './web_hybrid_balancer.js';

export interface HybridOpsHost {
  cfg: SilConfig;
  split: number;
  gpu: WebGpuEngine | null;
  wasm: WasmEngine | null;
  residency: HybridResidency;
  tel: Telemetry;
  warmedUp: boolean;
  switches: number;
  readonly splitHistogram: Map<number, number>;
  balancer: LoadBalancer;
  embed(token: number): Float32Array;
  requireGpu(): WebGpuEngine;
  requireWasm(): WasmEngine;
  resetKv(): void;
  stepInterior(token: number, pos: number, s: number, needHead: boolean): Promise<unknown>;
  chooseDecodeSplit(pos: number): number;
}

export async function migrateHybridKvSlice(
  host: HybridOpsHost,
  from: number,
  to: number,
  startPos: number,
  count: number,
  recordTel = true,
): Promise<void> {
  if (count <= 0 || from === to) return;
  const gpu = host.requireGpu();
  const wasm = host.requireWasm();
  const t0 = performance.now();
  const lo = Math.min(from, to);
  const hi = Math.max(from, to);
  if (to > from) {
    for (let l = lo; l < hi; l++) {
      const k = wasm.readKvSlice('k', l, startPos, count);
      const v = wasm.readKvSlice('v', l, startPos, count);
      gpu.writeKvSlice(l, startPos, count, k, v);
    }
  } else {
    const all = await gpu.readKvRange(lo, hi, startPos, count);
    const segLen = count * host.cfg.kvDim;
    for (let i = 0; i < hi - lo; i++) {
      const base = i * 2 * segLen;
      wasm.writeKvSlice('k', lo + i, startPos, all.subarray(base, base + segLen), count);
      wasm.writeKvSlice('v', lo + i, startPos, all.subarray(base + segLen, base + 2 * segLen), count);
    }
  }
  const ms = performance.now() - t0;
  if (recordTel) {
    host.tel.record('hybrid.migrate', ms);
    host.tel.debug(`migrated KV layers ${lo}..${hi - 1} (${to > from ? 'cpu→gpu' : 'gpu→cpu'}, ${count} pos @${startPos}) in ${ms.toFixed(2)} ms`);
  }
}

export async function runHybridPipePrefill(
  host: HybridOpsHost,
  tokens: ArrayLike<number>,
  start: number,
  pipeSplit: number,
  targetSplit: number,
  recordTel = true,
): Promise<void> {
  const P = tokens.length;
  const N = host.cfg.nLayers;
  if (P <= 0) return;

  if (start > 0 && host.split !== pipeSplit) {
    await migrateHybridKvSlice(host, host.split, pipeSplit, 0, start, recordTel);
  }
  host.split = pipeSplit;

  const gpu = host.requireGpu();
  const wasm = host.requireWasm();
  const B = P <= 8 ? Math.max(2, Math.ceil(P / 3)) : P <= 20 ? 4 : Math.min(8, Math.max(4, Math.ceil(P / 6)));
  let curIdx = 0;
  let curCount = Math.min(B, P);
  let curSlot: 0 | 1 = 0;
  let inflight = gpu.submitPrefillChunk(curSlot, tokens, 0, curCount, start, pipeSplit);
  let gpuWaitMs = 0;
  let cpuWorkMs = 0;

  while (curIdx < P) {
    const w0 = performance.now();
    await inflight.promise;
    gpuWaitMs += performance.now() - w0;
    const packed = inflight.readAndUnmap();
    const prevPos = start + curIdx;
    const prevCount = curCount;

    const nextIdx = curIdx + curCount;
    if (nextIdx < P) {
      const nextCount = Math.min(B, P - nextIdx);
      const nextSlot = (curSlot ^ 1) as 0 | 1;
      inflight = gpu.submitPrefillChunk(nextSlot, tokens, nextIdx, nextCount, start + nextIdx, pipeSplit);
      curSlot = nextSlot;
      curCount = nextCount;
    }

    const c0 = performance.now();
    wasm.runLayersBatch(prevPos, prevCount, pipeSplit, N, packed);
    cpuWorkMs += performance.now() - c0;

    curIdx = nextIdx;
  }

  if (targetSplit !== pipeSplit) {
    await migrateHybridKvSlice(host, pipeSplit, targetSplit, start, P, recordTel);
    host.split = targetSplit;
  }

  if (recordTel) {
    host.tel.record('hybrid.gpu', gpuWaitMs);
    host.tel.record('hybrid.cpu_layers', cpuWorkMs);
    host.tel.gauge('hybrid.split', host.split);
    host.splitHistogram.set(pipeSplit, (host.splitHistogram.get(pipeSplit) ?? 0) + P);
  }
}

export async function calibrateHybrid(
  host: HybridOpsHost,
  wasmModule: BufferSource | WebAssembly.Module,
  sil: SilInput,
  streamed: { total: number; perLayer: number; head: number },
  opts: { wasmMt?: BufferSource | null; threads?: number | 'auto' },
): Promise<void> {
  const c = host.cfg;
  const N = c.nLayers;
  const mid = Math.max(1, Math.floor(N / 2));
  const activeMB = streamed.total / 1048576;
  const gpu = host.gpu!;

  await gpu.forwardGreedy(0, 0);
  host.warmedUp = true;

  const gpuReps = activeMB <= 6 ? 5 : activeMB <= 20 ? 3 : 2;
  const gpuSamples: number[] = [];
  for (let r = 0; r < gpuReps; r++) {
    const t0 = performance.now();
    await gpu.forwardGreedy(r % Math.max(1, c.vocab), Math.min(r, c.maxSeq - 1));
    gpuSamples.push(performance.now() - t0);
  }
  const gpuFullMs = trimmedMean(gpuSamples);

  const emb0 = host.embed(1 % Math.max(1, c.vocab));
  let gpuMidMs = gpuFullMs * (mid / Math.max(1, N));
  if (N >= 2) {
    const t0 = performance.now();
    await gpu.runSegment({ x: emb0, pos: 0, l0: 0, l1: mid, head: false, read: true });
    gpuMidMs = performance.now() - t0;
  }

  const preBatch = Math.max(1, Math.min(c.maxSeq - 1, activeMB <= 200 ? 16 : 8));
  const calToks = new Int32Array(Math.max(16, preBatch));
  for (let i = 0; i < calToks.length; i++) calToks[i] = (i + 1) % Math.max(1, c.vocab);
  const tGp0 = performance.now();
  await gpu.prefill(calToks.subarray(0, preBatch), 0);
  const gpuPrefillTokMs = (performance.now() - tGp0) / preBatch;

  let cpuFullMs: number;
  let bC: number;
  let hC: number;
  let cpuPrefillTokMs: number;
  const canFitFullWasm = sil.byteLength <= 2048 * 1024 * 1024 - 64 * 1024 * 1024;

  if (activeMB <= 20 && canFitFullWasm) {
    host.wasm = await WasmEngine.create(wasmModule, sil, {
      firstLayer: 0, lastLayer: N, includeEmb: true, includeHead: true,
      wasmMt: opts.wasmMt, threads: opts.threads,
    });
    await host.wasm.forwardGreedy(0, 0);
    if (activeMB <= 4) await host.wasm.forwardGreedy(1 % Math.max(1, c.vocab), 1 % Math.max(1, c.maxSeq));

    const cpuReps = activeMB <= 6 ? 5 : 3;
    const cpuSamples: number[] = [];
    for (let r = 0; r < cpuReps; r++) {
      const t0 = performance.now();
      await host.wasm.forwardGreedy(r % Math.max(1, c.vocab), Math.min(r, c.maxSeq - 1));
      cpuSamples.push(performance.now() - t0);
    }
    cpuFullMs = trimmedMean(cpuSamples);

    const nTail = Math.max(1, N - mid);
    const tL0 = performance.now();
    host.wasm.runLayers(0, mid, N);
    bC = (performance.now() - tL0) / nTail;

    const tH0 = performance.now();
    host.wasm.headGreedy();
    hC = performance.now() - tH0;

    const tCp0 = performance.now();
    await host.wasm.prefill(calToks.subarray(0, preBatch), 0);
    cpuPrefillTokMs = (performance.now() - tCp0) / preBatch;
  } else {
    const includeProbeHead = activeMB <= 120;
    let probe: WasmEngine | null = await WasmEngine.create(wasmModule, sil, {
      firstLayer: 0,
      lastLayer: Math.min(1, N),
      includeEmb: false,
      includeHead: includeProbeHead,
    });
    probe.setHidden(emb0, null);
    if (activeMB <= 100) probe.runLayers(0, 0, Math.min(1, N));
    const tL0 = performance.now();
    probe.runLayers(0, 0, Math.min(1, N));
    bC = performance.now() - tL0;
    if (includeProbeHead && bC <= 2.0) {
      const tH0 = performance.now();
      probe.headGreedy();
      hC = performance.now() - tH0;
    } else {
      hC = bC * (streamed.head / Math.max(1, streamed.perLayer));
    }
    probe.destroy();
    probe = null;
    cpuFullMs = canFitFullWasm ? (N * bC + hC) : Infinity;
    cpuPrefillTokMs = canFitFullWasm ? (N * bC) : Infinity;
  }

  let pipeSplit: number | undefined;
  let pipePrefillTokMs: number | undefined;
  let migGpuToCpuPerLayerMs: number | undefined;
  const ratio = Math.max(gpuPrefillTokMs, cpuPrefillTokMs) / Math.max(1e-4, Math.min(gpuPrefillTokMs, cpuPrefillTokMs));
  const pipeTestN = Math.min(12, c.maxSeq - 1);
  if (N >= 4 && activeMB <= 32 && ratio <= 4.5 && pipeTestN >= 6 && Number.isFinite(cpuPrefillTokMs)) {
    const candSplit = Math.max(1, Math.min(N - 1, Math.round((N * cpuPrefillTokMs) / (gpuPrefillTokMs + cpuPrefillTokMs))));
    if (!host.wasm) {
      host.wasm = await WasmEngine.create(wasmModule, sil, {
        firstLayer: candSplit, lastLayer: N, includeEmb: false, includeHead: true,
        wasmMt: opts.wasmMt, threads: opts.threads,
      });
    }
    host.split = candSplit;
    await runHybridPipePrefill(host, calToks.subarray(0, 4), 0, candSplit, candSplit, false);
    const tPipe0 = performance.now();
    await runHybridPipePrefill(host, calToks.subarray(0, pipeTestN), 0, candSplit, candSplit, false);
    const pipeElapsed = performance.now() - tPipe0;
    pipeSplit = candSplit;
    pipePrefillTokMs = pipeElapsed / pipeTestN;

    if (host.wasm.firstLayer === 0) {
      const tMig0 = performance.now();
      await migrateHybridKvSlice(host, candSplit, 0, 0, pipeTestN, false);
      const migElapsed = performance.now() - tMig0;
      migGpuToCpuPerLayerMs = Math.max(0.005, (migElapsed - 0.12) / candSplit);
    }
  }

  host.balancer.setCalibration({
    gpuFullMs,
    cpuFullMs,
    gpuMidMs,
    midLayers: mid,
    bC,
    hC,
    gpuPrefillTokMs,
    cpuPrefillTokMs,
    pipeSplit,
    pipePrefillTokMs,
    migGpuToCpuPerLayerMs,
  });

  const decSplit = host.balancer.decodeSplit;
  let sMin = decSplit;
  let sMax = decSplit;
  for (const pLen of [1, 4, 8, 16, 32, Math.min(c.maxSeq, 128)]) {
    const pl = host.balancer.pickPrefill(pLen, decSplit, decSplit);
    if (pl.mode === 'cpu') sMin = 0;
    else if (pl.mode === 'gpu') sMax = N;
    else if (pl.mode === 'pipe') {
      sMin = Math.min(sMin, pl.pipeSplit);
      sMax = Math.max(sMax, pl.pipeSplit);
    }
  }

  const cpuToGpu = cpuFullMs / Math.max(1e-4, gpuFullMs);
  const gpuToCpu = gpuFullMs / Math.max(1e-4, cpuFullMs);

  if (sMin === N && (cpuToGpu >= 1.35 || activeMB > 20 || !canFitFullWasm)) {
    host.wasm?.destroy();
    host.wasm = null;
    host.residency = 'gpu-only';
    host.balancer.setBounds(N, N, 'gpu-only');
  } else if (sMax === 0 && canFitFullWasm && (gpuToCpu >= 1.35 || activeMB > 20)) {
    if (!host.wasm || host.wasm.firstLayer > 0 || !host.wasm.hasEmb) {
      host.wasm?.destroy();
      host.wasm = await WasmEngine.create(wasmModule, sil, {
        firstLayer: 0, lastLayer: N, includeEmb: true, includeHead: true,
        wasmMt: opts.wasmMt, threads: opts.threads,
      });
    }
    host.gpu?.destroy();
    host.gpu = null;
    host.residency = 'wasm-only';
    host.balancer.setBounds(0, 0, 'wasm-only');
  } else if ((sMin > 0 && sMin < N) || (sMax > 0 && sMax < N)) {
    if (sMax < N) host.gpu?.trimLayers(sMax, false);
    if (!host.wasm || host.wasm.firstLayer !== sMin || host.wasm.hasEmb !== (sMin === 0)) {
      host.wasm?.destroy();
      host.wasm = await WasmEngine.create(wasmModule, sil, {
        firstLayer: sMin,
        lastLayer: N,
        includeEmb: sMin === 0,
        includeHead: true,
        wasmMt: opts.wasmMt,
        threads: opts.threads,
      });
    }
    host.residency = sMin > 0 && sMax === N ? 'sliced-pipe' : sMin > 0 && sMax < N ? 'partitioned' : 'dual';
    const tag = sMin > 0 && sMax === N
      ? `sliced[${sMin}..${N})`
      : sMin > 0 && sMax < N
        ? `part[0..${sMax}|${sMin}..${N})`
        : `dual[${sMin}..${sMax}]`;
    host.balancer.setBounds(sMin, sMax, tag);
  } else {
    if (canFitFullWasm && (!host.wasm || host.wasm.firstLayer > 0 || !host.wasm.hasEmb)) {
      host.wasm?.destroy();
      host.wasm = await WasmEngine.create(wasmModule, sil, {
        firstLayer: 0, lastLayer: N, includeEmb: true, includeHead: true,
        wasmMt: opts.wasmMt, threads: opts.threads,
      });
    }
    host.residency = 'dual';
    host.balancer.setBounds(canFitFullWasm ? 0 : N, N, canFitFullWasm ? 'dual' : 'gpu-only');
  }

  host.resetKv();
  host.switches = 0;
  host.splitHistogram.clear();
  host.tel.info(`hybrid calibrated -> split ${host.balancer.decodeSplit}/${N} (${host.balancer.describe()})`);
}

export async function runHybridPrefill(
  host: HybridOpsHost,
  mode: 'auto' | 'fixed' | 'schedule',
  fixed: number,
  tokens: ArrayLike<number>,
  start = 0,
): Promise<void> {
  const P = tokens.length;
  if (P === 0) return;
  const N = host.cfg.nLayers;
  if (start + P > host.cfg.maxSeq) throw new Error('prefill beyond max_seq_len');

  if (mode === 'schedule') {
    for (let i = 0; i < P; i++) {
      const pos = start + i;
      const s = host.chooseDecodeSplit(pos);
      if (s !== host.split) {
        await migrateHybridKvSlice(host, host.split, s, 0, pos, true);
        host.split = s;
        host.switches++;
      }
      host.splitHistogram.set(s, (host.splitHistogram.get(s) ?? 0) + 1);
      host.tel.gauge('hybrid.split', s);
      await host.stepInterior(tokens[i], pos, s, false);
    }
    await host.gpu?.idle();
    return;
  }

  if (mode === 'fixed') {
    const s = fixed;
    if (s !== host.split) {
      await migrateHybridKvSlice(host, host.split, s, 0, start, true);
      host.split = s;
      host.switches++;
    }
    if (s === N) {
      const gpu = host.requireGpu();
      const t0 = performance.now();
      await gpu.prefill(tokens, start);
      host.tel.record('hybrid.gpu', performance.now() - t0);
      host.splitHistogram.set(N, (host.splitHistogram.get(N) ?? 0) + P);
      return;
    }
    if (s === 0) {
      const wasm = host.requireWasm();
      const t0 = performance.now();
      await wasm.prefill(tokens, start);
      host.tel.record('hybrid.cpu_layers', performance.now() - t0);
      host.splitHistogram.set(0, (host.splitHistogram.get(0) ?? 0) + P);
      return;
    }
    if (P >= 2) {
      await runHybridPipePrefill(host, tokens, start, s, s, true);
      return;
    }
    for (let i = 0; i < P; i++) await host.stepInterior(tokens[i], start + i, s, false);
    await host.gpu?.idle();
    return;
  }

  const targetSplit = host.balancer.decodeSplit;
  const plan = host.balancer.pickPrefill(P, host.split, targetSplit);

  if (plan.mode === 'pipe') {
    await runHybridPipePrefill(host, tokens, start, plan.pipeSplit, targetSplit, true);
    return;
  }

  if (plan.mode === 'gpu') {
    const gpu = host.requireGpu();
    if (start > 0 && host.split !== N) {
      await migrateHybridKvSlice(host, host.split, N, 0, start, true);
      host.switches++;
    }
    host.split = N;
    const t0 = performance.now();
    await gpu.prefill(tokens, start);
    host.tel.record('hybrid.gpu', performance.now() - t0);
    host.splitHistogram.set(N, (host.splitHistogram.get(N) ?? 0) + P);
    if (targetSplit !== N) {
      await migrateHybridKvSlice(host, N, targetSplit, start, P, true);
      host.split = targetSplit;
      host.switches++;
    }
    host.tel.gauge('hybrid.split', host.split);
    return;
  }

  const wasm = host.requireWasm();
  if (start > 0 && host.split !== 0) {
    await migrateHybridKvSlice(host, host.split, 0, 0, start, true);
    host.switches++;
  }
  host.split = 0;
  const inBrowserMain = typeof document !== 'undefined';
  const t0 = performance.now();
  if (inBrowserMain && host.cfg.dModel >= 768 && P > 2) {
    for (let i = 0; i < P; i++) {
      await host.stepInterior(tokens[i], start + i, 0, false);
      if ((i & 1) === 1) await new Promise((r) => setTimeout(r, 0));
    }
  } else {
    await wasm.prefill(tokens, start);
  }
  host.tel.record('hybrid.cpu_layers', performance.now() - t0);
  host.splitHistogram.set(0, (host.splitHistogram.get(0) ?? 0) + P);
  if (targetSplit !== 0) {
    await migrateHybridKvSlice(host, 0, targetSplit, start, P, true);
    host.split = targetSplit;
    host.switches++;
  }
  host.tel.gauge('hybrid.split', host.split);
}
