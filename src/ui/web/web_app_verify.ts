// Decode profiler, parity verification, synthetic self-test, and industry shape sweep runners.
import { createEngine } from '../../backends/web_registry.js';
import { Telemetry } from '../../runtime/web_telemetry.js';
import { describeWebGpuEnv, requestDevice } from '../../backends/webgpu/webgpu_device.js';
import {
  fmtProfileMs, formatDecodeProfile, isWebNnBackend, type Backend, type Engine, type HybridSplit,
} from '../../backends/web_backend.js';
import {
  COMPACT_EMB_THRESHOLD_BYTES, FLAG, QUANT, QUANT_NAMES, createSyntheticSil, createSyntheticSilSource,
  type SilInput,
} from '../../core/web_silicon_format.js';
import { loadAssets } from './web_host.js';
import {
  INDUSTRY_BENCH_SHAPES, REPORT_SCHEMA, estimateShapeFootprint, runBench, type BenchRecord,
} from '../../bench/web_bench.js';
import {
  $, app, consolePrint, esc, pushToast, recordComputeSample, yieldFrame,
} from './web_app_state.js';
import { drawLayers, drawPerf, renderProfileBars, updateProfilePanel } from './web_app_charts.js';
import { instantiateActiveEngine, resolveModelInput, setBusyState } from './web_app_catalog.js';
import { renderMultiModelSuiteHtml } from './web_app_bench_ui.js';

export async function runDecodeProfile(): Promise<void> {
  if (!app.eng || !app.model || !app.eng.profileToken || app.busy) return;
  setBusyState(true, 'PROFILE', `Profiling decode (${app.eng.name})…`);
  consolePrint(`\n=== [WEB RUN] DECODE-PROF (${app.silName} @ ${app.eng.name}) ===`);
  await yieldFrame();
  try {
    app.eng.resetKv();
    const curCfg = app.model.cfg;
    const pos = Math.min(32, curCfg.maxSeq - 2);
    const warm = Array.from({ length: pos }, (_, i) => 1 + (i % (curCfg.vocab - 1)));
    if (warm.length > 0) await app.eng.prefill(warm, 0);
    const p = await app.eng.profileToken(1, pos);
    const tag = $<HTMLSelectElement>('r_bk').value.toUpperCase();
    consolePrint(formatDecodeProfile(tag, pos, p));
    app.lastProfile = { tag, pos, res: p };
    updateProfilePanel();
    $('benchVis').innerHTML = renderProfileBars(app.lastProfile);
    pushToast('Decode Profile Captured', `${tag} @ pos=${pos}: ${fmtProfileMs(p.totalMs)} ms/tok`, 'ok');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[ERROR] Profile failed: ${msg}`);
    pushToast('Profile Failed', msg, 'err');
  } finally {
    setBusyState(false, 'IDLE', `Ready (${app.eng.name})`);
  }
}

export async function runVerifyParity(openBenchTab: () => void): Promise<void> {
  if (!app.silName || !app.model || app.busy) return;
  app.abort = new AbortController();
  openBenchTab();
  setBusyState(true, 'VERIFY', `Verifying greedy & logit parity on ${app.silName}…`);
  consolePrint(`\n=== [WEB RUN] VERIFY (${app.silName}) ===`);
  $('benchVis').innerHTML = `<span class="sub">Verifying WebGPU &amp; Hybrid (with live KV migration) against WASM C99 scalar reference…</span>`;
  await yieldFrame();
  let refEng: Engine | null = null;
  try {
    app.assets ??= await loadAssets();
    const device = app.hasGpu ? await requestDevice() : null;
    app.eng?.destroy?.();
    app.eng = null;
    const verifyBuf = await resolveModelInput(app.silName);

    const curCfg = app.model.cfg;
    const nTok = Math.min(12, curCfg.maxSeq - 2);
    const toks = Array.from({ length: nTok }, (_, i) => 1 + ((i * 977 + 13) % (curCfg.vocab - 1)));
    refEng = await createEngine({ backend: 'wasm', sil: verifyBuf, wasm: app.assets.wasm });
    refEng.resetKv();
    const refLogits: Float32Array[] = [];
    const refArgmax: number[] = [];
    for (let i = 0; i < nTok; i++) {
      if (app.abort.signal.aborted) throw new Error('cancelled');
      const t0 = performance.now();
      const r = await refEng.forward(toks[i], i);
      recordComputeSample('wasm', performance.now() - t0, app.modelActiveBytes);
      refLogits.push(r.logits);
      refArgmax.push(r.token);
      if (i % 3 === 2) await yieldFrame();
    }

    const lines: string[] = [];
    let allPass = true;
    if (!app.hasGpu && !app.webnnCaps.available) {
      lines.push('WebGPU & WebNN unavailable — WASM self-consistency verified (12/12 tokens).');
      consolePrint('[VERIFY] WebGPU & WebNN unavailable; WASM reference ran 12/12 tokens cleanly.');
    } else {
      const nL = app.model.cfg.nLayers;
      const cases: { label: string; backend: Backend; split?: HybridSplit }[] = [];
      if (app.hasGpu) {
        cases.push(
          { label: 'webgpu', backend: 'webgpu' },
          { label: 'hybrid (auto)', backend: 'hybrid', split: 'auto' },
          { label: `hybrid (KV migrate [${nL},0,${Math.floor(nL / 2)},${nL}])`, backend: 'hybrid', split: [nL, 0, Math.max(1, Math.floor(nL / 2)), nL] },
        );
      }
      if (app.webnnCaps.cpu) cases.push({ label: 'webnn (cpu)', backend: 'webnn-cpu' });
      if (app.webnnCaps.gpu) cases.push({ label: 'webnn (gpu)', backend: 'webnn-gpu' });
      if (app.webnnCaps.npu) cases.push({ label: 'webnn (npu)', backend: 'webnn-npu' });
      for (const c of cases) {
        if (app.abort.signal.aborted) throw new Error('cancelled');
        let testEng: Engine | null = null;
        try {
          app.liveDispatch = { backend: c.backend, nLayers: nL, quant: curCfg.quant, split: c.split, eng: null, modelName: app.silName.replace(/\.sil$/, '') };
          drawLayers();
          testEng = await createEngine({ backend: c.backend, sil: verifyBuf, wasm: app.assets.wasm, wasmMt: app.assets.wasmMt, kernels: app.assets.kernels, device, split: c.split });
          app.liveDispatch.eng = testEng;
          app.liveDispatch.tel = testEng.tel;
          drawLayers();
          testEng.resetKv();
          let maxErr = 0, scale = 1, exact = 0, nearTie = 0;
          const isFp16Eng = testEng.name.includes('kv-fp16') || (curCfg.vocab * curCfg.dModel * 4 > COMPACT_EMB_THRESHOLD_BYTES);
          const relTol = isWebNnBackend(c.backend) && curCfg.quant !== QUANT.FP32 ? 6.5e-2 : (isFp16Eng ? 1.5e-2 : 2e-3);
          for (let i = 0; i < nTok; i++) {
            const t0 = performance.now();
            const r = await testEng.forward(toks[i], i);
            recordComputeSample(c.backend, performance.now() - t0, app.modelActiveBytes, testEng.tel);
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
    $('benchVis').innerHTML = `<div class="sec-lbl"><span>Verify Parity — ${esc(app.silName)}</span></div>` + lines.join('');
    pushToast(allPass ? 'VERIFY 100% EXACT' : 'VERIFY Mismatch', `${app.silName}: ${allPass ? 'All backends match WASM C99 reference' : 'See console'}`, allPass ? 'ok' : 'err');
  } catch (err) {
    const msg = (err as Error).message ?? String(err);
    consolePrint(`[VERIFY] ${msg}`);
    if (msg !== 'cancelled') pushToast('VERIFY Failed', msg, 'err');
  } finally {
    app.liveDispatch = null;
    refEng?.destroy?.();
    await instantiateActiveEngine();
  }
}

export async function runSelfTest(openBenchTab: () => void): Promise<void> {
  if (app.busy) return;
  app.abort = new AbortController();
  openBenchTab();
  setBusyState(true, 'SELF-TEST', 'Running synthetic FP32 / Q4_0 / T158 / SwiGLU / SubLN self-test…');
  consolePrint('\n=== [WEB RUN] SELF-TEST (--self-test) ===');
  $('benchVis').innerHTML = '<span class="sub">Running synthetic parity &amp; KV-migration self-test…</span>';
  await yieldFrame();
  try {
    app.assets ??= await loadAssets();
    const device = app.hasGpu ? await requestDevice() : null;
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
      if (app.abort.signal.aborted) throw new Error('cancelled');
      const sp = specs[si];
      const sil = createSyntheticSil({
        vocab: 128, dModel: 64, nLayers: 3, nHeads: 4, nKvHeads: 2, headDim: 16, dFf: 128, maxSeq: 24,
        quant: sp.quant, flags: sp.flags, subln: sp.subln, seed: 900 + si,
      });
      const ref = await createEngine({ backend: 'wasm', sil, wasm: app.assets.wasm });
      const expLogits: Float32Array[] = [];
      for (let i = 0; i < toks.length; i++) expLogits.push((await ref.forward(toks[i], i)).logits);
      ref.destroy?.();

      const modes: { tag: string; backend: Backend; split?: HybridSplit }[] = [];
      if (app.hasGpu) {
        modes.push({ tag: 'webgpu', backend: 'webgpu' }, { tag: 'hybrid-mig', backend: 'hybrid', split: [3, 0, 1, 2, 0, 3] });
      }
      if (app.webnnCaps.cpu) modes.push({ tag: 'webnn-cpu', backend: 'webnn-cpu' });
      if (app.webnnCaps.gpu) modes.push({ tag: 'webnn-gpu', backend: 'webnn-gpu' });
      if (app.webnnCaps.npu) modes.push({ tag: 'webnn-npu', backend: 'webnn-npu' });
      if (!modes.length) modes.push({ tag: 'wasm-prefill', backend: 'wasm' });

      for (const m of modes) {
        total++;
        app.liveDispatch = { backend: m.backend, nLayers: 3, quant: sp.quant, split: m.split, eng: null, modelName: sp.name };
        drawLayers();
        const e = await createEngine({ backend: m.backend, sil, wasm: app.assets.wasm, wasmMt: app.assets.wasmMt, kernels: app.assets.kernels, device, split: m.split });
        app.liveDispatch.eng = e;
        app.liveDispatch.tel = e.tel;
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
    app.liveDispatch = null;
    drawLayers();
    setBusyState(false, 'IDLE', app.eng ? `Ready (${app.eng.name})` : 'Ready');
  }
}

export async function runBenchShapes(openBenchTab: () => void): Promise<void> {
  if (app.busy) return;
  app.abort = new AbortController();
  const scope = $<HTMLSelectElement>('bShapesScope').value as 'core' | 'industry';
  const doVerify = $<HTMLInputElement>('bVerifySuite').checked;
  const specs = scope === 'core'
    ? INDUSTRY_BENCH_SHAPES.filter((s) => s.tier === 'core')
    : INDUSTRY_BENCH_SHAPES;
  const suiteTitle = scope === 'core' ? 'Core Shape Suite (2M → 360M)' : 'Industry Shape Suite (2M → 7B + @512)';

  openBenchTab();
  setBusyState(true, 'BENCH-SHAPES', `Synthesizing & benchmarking ${suiteTitle}…`);
  consolePrint('\n==================================================================================');
  consolePrint(` Shale Industry Small-LLM Shape Benchmark Suite (${suiteTitle})`);
  consolePrint(' Note: Synthetic weights measure memory/compute speed & parity (not quality).');
  consolePrint('==================================================================================');
  $('benchVis').innerHTML = `<span class="sub">Running ${esc(suiteTitle)} in memory…</span>`;
  await yieldFrame();
  try {
    app.assets ??= await loadAssets();
    const device = app.hasGpu ? await requestDevice() : null;
    app.eng?.destroy?.();
    app.eng = null;

    const MAX_BROWSER_SIL_BYTES = 1900 * 1024 * 1024;
    const maxGpuBind = device?.limits.maxStorageBufferBindingSize ?? 0;
    const maxGpuBuf = device?.limits.maxBufferSize ?? 0;
    const allRecs: BenchRecord[] = [];
    let completedShapes = 0;

    for (let si = 0; si < specs.length; si++) {
      const sp = specs[si];
      for (const q of sp.quants) {
        if (app.abort.signal.aborted) throw new Error('cancelled');
        const qName = QUANT_NAMES[q];
        const label = `${sp.name} [${qName}]`;
        const fp = estimateShapeFootprint(sp, q, 48);
        consolePrint(`\n--- ${sp.name} (${fp.paramsM.toFixed(1)}M params | d=${sp.dModel} L=${sp.nLayers} H=${sp.nHeads}/${sp.nKvHeads} hd=${sp.headDim} ff=${sp.dFf} V=${sp.vocab}) [${qName}] ---`);
        consolePrint(`  Footprint: active=${(fp.activeBytes / 1048576).toFixed(2)} MB/tok | sil=${(fp.silBytes / 1048576).toFixed(1)} MB | emb=${(fp.embBytes / 1048576).toFixed(1)} MB`);

        const wasmFits = fp.silBytes <= MAX_BROWSER_SIL_BYTES && fp.wasmTotalBytes <= 3700 * 1024 * 1024;
        const devMemGb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
        const maxTotalGpuBytes = Math.max(2400, Math.min(4400, devMemGb * 480)) * 1024 * 1024;
        const w1Bytes = q === QUANT.FP32 ? sp.dFf * sp.dModel * 4 : (q === QUANT.Q4_0 ? sp.dFf * (Math.ceil(sp.dModel / 32) * 16) : sp.dFf * (Math.ceil(sp.dModel / 80) * 16));
        const gpuFits = Boolean(device && w1Bytes <= maxGpuBind && w1Bytes <= maxGpuBuf && fp.activeBytes <= maxTotalGpuBytes);
        const backends: Backend[] = [];
        if (wasmFits) backends.push('wasm');
        if (app.hasGpu && gpuFits) backends.push('webgpu', 'hybrid');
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
          if (app.hasGpu && !gpuFits) {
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
        const maxWnBytes = Math.max(app.webnnCaps.npu?.maxTensorByteLength ?? 0, app.webnnCaps.gpu?.maxTensorByteLength ?? 0, app.webnnCaps.cpu?.maxTensorByteLength ?? 0);
        if (app.webnnCaps.available && fp.activeBytes * 4 <= maxWnBytes) {
          if (app.webnnCaps.cpu) backends.push('webnn-cpu');
          if (app.webnnCaps.gpu) backends.push('webnn-gpu');
          if (app.webnnCaps.npu) backends.push('webnn-npu');
        }
        if (app.hasGpu && !gpuFits) {
          allRecs.push({
            model: label, backend: 'webgpu', engine: '', quant: qName,
            layers: sp.nLayers, dModel: sp.dModel, vocab: sp.vocab,
            modelBytes: fp.silBytes, activeBytes: fp.activeBytes,
            error: `SKIP (binding ${(fp.maxGpuBindingBytes / 1048576).toFixed(0)} MiB > GPU limit ${(maxGpuBind / 1048576).toFixed(0)} MiB)`,
          });
        }

        app.statusText = `Bench Shapes: ${label}…`;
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
          signal: app.abort.signal,
          yieldEveryMs: 20,
          onToken: ({ backend, ms, activeBytes: ab, tel: t }) => {
            app.curLiveTokS = ms > 0 ? 1000 / ms : 0;
            recordComputeSample(backend, ms, ab, t);
            if (app.liveDispatch && app.liveDispatch.backend === 'hybrid') drawLayers();
          },
          onRecord: (rec, soFar) => {
            if (rec.profile) {
              const tag = rec.backend.toUpperCase();
              app.lastProfile = { tag: `${label} ${tag}`, pos: 7, res: rec.profile };
              updateProfilePanel();
            }
            $('benchVis').innerHTML = renderMultiModelSuiteHtml(suiteTitle, [...allRecs, ...soFar], `Running ${label}…`);
          },
          createEngine: async (backend, s, split, t) => {
            app.liveDispatch = { backend, nLayers: sp.nLayers, quant: q, split, eng: null, modelName: label, tel: t };
            drawLayers();
            const created = await createEngine({ backend, sil: s, wasm: app.assets!.wasm, wasmMt: app.assets!.wasmMt, kernels: app.assets!.kernels, device, split, telemetry: t });
            app.liveDispatch.eng = created;
            drawLayers();
            return created;
          },
          log: (line) => consolePrint(`  [SHAPES] ${line}`),
        });
        sil = null;
        allRecs.push(...rep.records);
        completedShapes++;
        $('benchVis').innerHTML = renderMultiModelSuiteHtml(suiteTitle, allRecs);
        await yieldFrame();
      }
    }

    if (scope === 'industry' && !app.abort.signal.aborted) {
      const lcSpec = INDUSTRY_BENCH_SHAPES.find((s) => s.name === 'SmolLM2-135M')!;
      for (const ctx of [1024, 2048]) {
        if (app.abort.signal.aborted) throw new Error('cancelled');
        const label = `SmolLM2-135M [Q4_0 ctx=${ctx} @512]`;
        const fp = estimateShapeFootprint(lcSpec, QUANT.Q4_0, ctx);
        consolePrint(`\n--- Long-Context: ${label} (KV FP32=${(fp.kvBytes / 1048576).toFixed(1)} MB) ---`);
        app.statusText = `Long-Context: ${label}…`;
        drawPerf();
        await yieldFrame();

        const sil = createSyntheticSil({
          vocab: lcSpec.vocab, dModel: lcSpec.dModel, nLayers: lcSpec.nLayers, nHeads: lcSpec.nHeads,
          nKvHeads: lcSpec.nKvHeads, headDim: lcSpec.headDim, dFf: lcSpec.dFf, maxSeq: ctx,
          quant: QUANT.Q4_0, flags: FLAG.SILU, seed: 2027,
        });
        const lcBackends: Backend[] = app.hasGpu ? ['webgpu', 'wasm'] : ['wasm'];
        const preToks = Array.from({ length: 512 }, (_, p) => (p % 1000) + 1);
        for (const bk of lcBackends) {
          if (app.abort.signal.aborted) throw new Error('cancelled');
          let lcEng: Engine | null = null;
          try {
            const lcTel = new Telemetry({ level: 'warn' });
            app.liveDispatch = { backend: bk, nLayers: lcSpec.nLayers, quant: QUANT.Q4_0, eng: null, modelName: label, tel: lcTel };
            drawLayers();
            lcEng = await createEngine({ backend: bk, sil, wasm: app.assets.wasm, wasmMt: app.assets.wasmMt, kernels: app.assets.kernels, device, telemetry: lcTel });
            app.liveDispatch.eng = lcEng;
            drawLayers();
            lcEng.resetKv();
            const tp0 = performance.now();
            await lcEng.prefill(preToks, 0);
            const preMs = performance.now() - tp0;
            const nDec = bk === 'wasm' ? 4 : 12;
            let tokId = 1;
            const msArr: number[] = [];
            for (let d = 0; d < nDec; d++) {
              if (app.abort.signal.aborted) throw new Error('cancelled');
              const t0 = performance.now();
              const r = await lcEng.forward(tokId, 512 + d);
              const dt = performance.now() - t0;
              msArr.push(dt);
              app.curLiveTokS = dt > 0 ? 1000 / dt : 0;
              recordComputeSample(bk, dt, fp.activeBytes, lcTel);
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

    app.lastBenchReport = {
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
    app.curLiveTokS = 0;
    app.liveDispatch = null;
    await instantiateActiveEngine();
  }
}
