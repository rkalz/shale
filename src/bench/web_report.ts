// Markdown rendering of bench reports (no Node APIs: usable in the browser too).
import type { BenchRecord, BenchReport } from './web_bench.js';

const f = (x: number | undefined, d = 1): string => (x === undefined || !Number.isFinite(x) ? '–' : x.toFixed(d));
const key = (r: BenchRecord): string => `${r.model}|${r.backend}${r.split !== undefined ? '@' + String(r.split) : ''}`;
const label = (r: BenchRecord): string => `${r.backend}${r.split === 'auto' ? ' (auto)' : r.split ? ` (gpu ${r.split}/${r.layers})` : ''}`;

export function renderReport(rep: BenchReport, baseline?: BenchReport, thresholdPct = 10): { md: string; failures: string[] } {
  const out: string[] = [], failures: string[] = [];
  const e = rep.env as { userAgent?: string; gpu?: { vendor?: string; architecture?: string; description?: string } | null; timestampQuery?: boolean; hardwareConcurrency?: number };
  out.push(`# Shale web benchmark${rep.label ? ' — ' + rep.label : ''}`, '');
  out.push(`- when: ${rep.timestamp}`, `- agent: ${e.userAgent ?? '?'}`);
  if (e.gpu) out.push(`- gpu: ${[e.gpu.vendor, e.gpu.architecture, e.gpu.description].filter(Boolean).join(' ')} (timestamp-query: ${e.timestampQuery ? 'yes' : 'no'})`);
  out.push(`- cpu threads: ${e.hardwareConcurrency ?? '?'}`);
  const o = rep.options;
  out.push(`- prompt ${o.promptTokens}, decode ${o.decodeTokens}/run × ${o.repeats} runs, warmup ${o.warmupTokens}`, '');

  const models = [...new Set(rep.records.map((r) => r.model))];
  const base = new Map((baseline?.records ?? []).map((r) => [key(r), r]));

  if (models.length > 1) {
    const hasWnCpu = rep.records.some((r) => r.backend === 'webnn-cpu');
    const hasWnGpu = rep.records.some((r) => r.backend === 'webnn-gpu');
    const hasWnNpu = rep.records.some((r) => r.backend === 'webnn-npu');
    const extraHdr = [
      hasWnCpu ? 'webnn-cpu tok/s' : '',
      hasWnGpu ? 'webnn-gpu tok/s' : '',
      hasWnNpu ? 'webnn-npu tok/s' : '',
    ].filter(Boolean);
    const extraSep = extraHdr.map(() => '--:');
    out.push('## Multi-Model Suite Summary', '');
    out.push(`| model | quant & shape | streamed/tok | wasm tok/s | webgpu tok/s | hybrid (auto) tok/s |${extraHdr.length ? ' ' + extraHdr.join(' | ') + ' |' : ''} vs wasm | peak GB/s | verify |`);
    out.push(`|:--|:--|--:|--:|--:|--:|${extraSep.length ? extraSep.join('|') + '|' : ''}--:|--:|:--:|`);
    for (const m of models) {
      const recs = rep.records.filter((r) => r.model === m);
      const first = recs[0];
      const w = recs.find((r) => r.backend === 'wasm' && !r.error);
      const g = recs.find((r) => r.backend === 'webgpu' && !r.error);
      const h = recs.find((r) => r.backend === 'hybrid' && (r.split === 'auto' || r.split === undefined) && !r.error);
      const wc = recs.find((r) => r.backend === 'webnn-cpu' && !r.error);
      const wg = recs.find((r) => r.backend === 'webnn-gpu' && !r.error);
      const wn = recs.find((r) => r.backend === 'webnn-npu' && !r.error);
      const valid = recs.filter((r) => !r.error && r.decodeTokPerSec);
      const best = valid.length ? valid.reduce((a, b) => (b.decodeTokPerSec! > a.decodeTokPerSec! ? b : a)) : undefined;
      const peakGbs = valid.length ? Math.max(...valid.map((r) => r.effectiveGBs ?? 0)) : undefined;
      const nonWasm = [g, h, wc, wg, wn].filter((r): r is BenchRecord => Boolean(r && r.decodeTokPerSec));
      const bestAccel = nonWasm.length ? Math.max(...nonWasm.map((r) => r.decodeTokPerSec!)) : undefined;
      const vs = w?.decodeTokPerSec && bestAccel ? `${f(bestAccel / w.decodeTokPerSec, 2)}×` : '–';
      const verRecs = recs.filter((r) => r.verify);
      const ver = verRecs.length === 0 ? '–'
        : verRecs.every((r) => r.verify!.pass)
          ? `✅ ${Math.max(...verRecs.map((r) => r.verify!.maxAbsDiff)).toExponential(1)}`
          : '❌ FAIL';
      const fmtCell = (r: BenchRecord | undefined): string =>
        !r ? '–' : (r === best ? `**${f(r.decodeTokPerSec)}**` : f(r.decodeTokPerSec));
      const extraCells = [
        hasWnCpu ? fmtCell(wc) : '',
        hasWnGpu ? fmtCell(wg) : '',
        hasWnNpu ? fmtCell(wn) : '',
      ].filter(Boolean);
      out.push(`| **${m}** | ${first.quant} (L=${first.layers}, d=${first.dModel}, V=${first.vocab}) | ${(first.activeBytes / 1048576).toFixed(2)} MiB | ${fmtCell(w)} | ${fmtCell(g)} | ${fmtCell(h)} |${extraCells.length ? ' ' + extraCells.join(' | ') + ' |' : ''} ${vs} | ${f(peakGbs, 2)} | ${ver} |`);
    }
    out.push('');
  }

  for (const m of models) {
    const recs = rep.records.filter((r) => r.model === m);
    const first = recs[0];
    out.push(`## ${m}`, '', `${first.quant}, ${first.layers} layers, d=${first.dModel}, vocab=${first.vocab}, ${(first.modelBytes / 1048576).toFixed(2)} MiB file / ${(first.activeBytes / 1048576).toFixed(2)} MiB streamed per token`, '');
    const wasm = recs.find((r) => r.backend === 'wasm' && !r.error);
    out.push('| backend | decode tok/s | ±σ | p50 ms | p95 ms | p99 ms | prefill tok/s | eff. GB/s | vs wasm | verify | Δ baseline |', '|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--:|--:|');
    for (const r of recs) {
      if (r.error) { out.push(`| ${label(r)} | ERROR: ${r.error} |||||||||`); failures.push(`${m} ${label(r)}: ${r.error}`); continue; }
      const sd = r.repeatsTokPerSec ? Math.sqrt(r.repeatsTokPerSec.reduce((a, b) => a + (b - r.decodeTokPerSec!) ** 2, 0) / r.repeatsTokPerSec.length) : undefined;
      const vs = wasm && r !== wasm ? `${f(r.decodeTokPerSec! / wasm.decodeTokPerSec!, 2)}×` : '–';
      const v = r.verify ? (r.verify.pass ? `✅ ${r.verify.maxAbsDiff.toExponential(1)}` : `❌ ${r.verify.maxAbsDiff.toExponential(1)}`) : '–';
      if (r.verify && !r.verify.pass) failures.push(`${m} ${label(r)}: verify failed (max|Δ|=${r.verify.maxAbsDiff})`);
      let d = '–';
      const b = base.get(key(r));
      if (b && b.decodeTokPerSec && r.decodeTokPerSec) {
        const pct = 100 * (r.decodeTokPerSec / b.decodeTokPerSec - 1);
        d = `${pct >= 0 ? '+' : ''}${pct.toFixed(1)}%`;
        if (pct < -thresholdPct) { d += ' ⚠️'; failures.push(`${m} ${label(r)}: decode ${pct.toFixed(1)}% vs baseline (threshold -${thresholdPct}%)`); }
      }
      out.push(`| ${label(r)} | **${f(r.decodeTokPerSec)}** | ${f(sd)} | ${f(r.decodeMs?.p50, 2)} | ${f(r.decodeMs?.p95, 2)} | ${f(r.decodeMs?.p99, 2)} | ${f(r.prefillTokPerSec)} | ${f(r.effectiveGBs, 2)} | ${vs} | ${v} | ${d} |`);
    }
    out.push('');
    const sweep = recs.filter((r) => r.backend === 'hybrid' && typeof r.split === 'number' && !r.error && r.decodeTokPerSec);
    if (sweep.length > 1) {
      const best = sweep.reduce((a, b) => (b.decodeTokPerSec! > a.decodeTokPerSec! ? b : a));
      out.push(`**Hybrid split sweep** — best split: ${best.split}/${best.layers} GPU layers at ${f(best.decodeTokPerSec)} tok/s`, '');
      const mx = Math.max(...sweep.map((s) => s.decodeTokPerSec!));
      for (const s of sweep) out.push(`    split ${String(s.split).padStart(2)} ${'█'.repeat(Math.round(30 * s.decodeTokPerSec! / mx))} ${f(s.decodeTokPerSec)}`);
      out.push('');
    }
    for (const r of recs.filter((x) => x.scheduler)) {
      const sc = r.scheduler!;
      const hist = Object.entries(sc.histogram).map(([k, v]) => `${k}:${v}`).join(' ');
      out.push(`**Load balancer — ${label(r)}**: ended at split ${sc.split}/${r.layers}, ${sc.switches} switches, steps per split {${hist}}; ${sc.model}`, '');
    }
    const burstRecs = recs.filter((x) => !x.error && x.burstTokPerSec !== undefined);
    if (burstRecs.length) {
      out.push(`**Multi-token decode burst (K=8)** — ${burstRecs.map((r) => `${label(r)}: **${f(r.burstTokPerSec)} tok/s**`).join(' · ')}`, '');
    }
    const memRecs = recs.filter((x) => !x.error && (x.wasmMemoryBytes !== undefined || x.gpuBufferBytes !== undefined || x.webnnBufferBytes !== undefined));
    if (memRecs.length) {
      const parts = memRecs.map((r) => {
        const wMb = (r.wasmMemoryBytes ?? 0) / 1048576;
        const tNote = r.wasmPoolThreads && r.wasmPoolThreads > 1 ? `, ${r.wasmPoolThreads}T SAB` : '';
        const gMb = (r.gpuBufferBytes ?? 0) / 1048576;
        const nMb = (r.webnnBufferBytes ?? 0) / 1048576;
        const tot = wMb + gMb + nMb;
        return nMb > 0
          ? `${label(r)}: ${tot.toFixed(1)} MiB (webnn ${nMb.toFixed(1)})`
          : `${label(r)}: ${tot.toFixed(1)} MiB (wasm ${wMb.toFixed(1)} + gpu ${gMb.toFixed(1)}${tNote})`;
      });
      out.push(`**Device memory** — ${parts.join(' · ')}`, '');
    }
    for (const r of recs) {
      const p = r.profile; if (!p) continue;
      out.push(`**Profile — ${label(r)}** (${p.method}, ${f(p.totalMs, 3)} ms/token profiled)`, '', '| kernel | ms/token | % | dispatches |', '|:--|--:|--:|--:|');
      for (const [k, v] of Object.entries(p.byKind).sort((a, b) => b[1].ms - a[1].ms)) out.push(`| ${k} | ${f(v.ms, 3)} | ${f(100 * v.ms / p.totalMs, 1)}% | ${v.count} |`);
      const pl = p.perLayer;
      if (pl.length) {
        const mx = Math.max(...pl);
        out.push('', 'per-layer ms: ' + pl.map((v) => f(v, 2)).join(' '));
        out.push(`slowest layer: ${pl.indexOf(mx)} (${f(mx, 3)} ms)`);
      }
      out.push('');
    }
    const ph = recs.filter((r) => r.phases && Object.keys(r.phases).some((k) => k.startsWith('hybrid.')));
    for (const r of ph) {
      out.push(`**Hybrid phase breakdown (${label(r)})**: ` + Object.entries(r.phases!).filter(([k]) => k.startsWith('hybrid.')).map(([k, v]) => `${k.slice(7)} ${f(v.meanMs, 3)} ms`).join(' · '), '');
    }
  }
  if (failures.length) out.push('## Failures', '', ...failures.map((x) => `- ${x}`), '');
  return { md: out.join('\n'), failures };
}

