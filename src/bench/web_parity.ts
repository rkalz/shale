// Parity harness: compares web engines against logits produced by the native portable
// scalar backend (scripts/web/gen_reference.c). Platform-agnostic: the host supplies engines
// (Node: wasm only; browser with WebGPU: wasm + webgpu + hybrid).
import { parseSil, QUANT } from '../core/web_silicon_format.js';
import { isWebNnBackend, type Backend, type Engine, type EngineFactory, type HybridSplit } from '../backends/web_backend.js';
import { Telemetry } from '../runtime/web_telemetry.js';

export const CASES = ['fp32', 'q4', 't158', 't158_subln', 'q4_silu', 't158_odd'];

interface Ref { tokens: number[]; argmax: number[]; logits: number[][] }
export interface ParityResult { label: string; pass: boolean }

export interface ParityOptions {
  load(rel: string, kind: 'buffer'): Promise<ArrayBuffer>;
  load(rel: string, kind: 'json'): Promise<Ref>;
  createEngine: EngineFactory;
  backends?: Backend[];
  tol?: number;
  log?: (line: string) => void;
}

export async function runParity(o: ParityOptions): Promise<ParityResult[]> {
  const { load, createEngine, backends = ['wasm'], tol = 2e-3, log = console.log } = o;
  const results: ParityResult[] = [];
  for (const name of CASES) {
    const sil = await load(`${name}.sil`, 'buffer');
    const ref = await load(`${name}.ref.json`, 'json');
    let fullGpuBytes = 0;
    const parsedCfg = parseSil(sil).cfg;
    for (const backend of backends) {
      const nL = parsedCfg.nLayers;
      const effTol = isWebNnBackend(backend) && parsedCfg.quant !== QUANT.FP32 ? Math.max(tol, 6.5e-2) : tol;
      // fixed splits, the live load balancer, and deterministic schedules that force KV migration both ways
      const splits: (HybridSplit | undefined)[] = backend === 'hybrid'
        ? [1, 2].filter((s) => s < nL).concat(['auto' as never], [[nL, 0, 1, nL - 1, 0, nL, 1] as never, [0, nL, 0, nL] as never]) : [undefined];
      for (const split of splits) {
        const label = `${name}/${backend}${split === undefined ? '' : '@' + (Array.isArray(split) ? 'sched[' + split.join(',') + ']' : String(split))}`;
        let eng: Engine | null = null;
        try {
          const testDetach = backend === 'webgpu' || (backend === 'hybrid' && split === 1);
          const silInput = testDetach ? sil.slice(0) : sil;
          const tel = new Telemetry({ level: 'warn' });
          eng = await createEngine(backend, silInput, split, tel);
          if (testDetach && eng.detachHostBuffer) {
            eng.detachHostBuffer();
            // Poison original .sil bytes with 0xFF to prove zero dangling views into detached host buffer
            new Uint8Array(silInput).fill(0xff);
          }
          const gpuB = Number(tel.gauges.get('gpu.buffer_bytes') ?? 0);
          if (backend === 'webgpu') fullGpuBytes = gpuB;
          const memOk = !(backend === 'hybrid' && typeof split === 'number' && split > 0 && split < nL && fullGpuBytes > 0)
            || (gpuB > 0 && gpuB < fullGpuBytes);
          let maxErr = 0, scale = 0, argmaxOk = 0, flips = 0;
          eng.resetKv();
          for (let i = 0; i < ref.tokens.length; i++) {
            const r = await eng.forward(ref.tokens[i], i);
            const exp = ref.logits[i];
            for (let j = 0; j < exp.length; j++) {
              maxErr = Math.max(maxErr, Math.abs(r.logits[j] - exp[j]));
              scale = Math.max(scale, Math.abs(exp[j]));
            }
            if (r.token === ref.argmax[i]) argmaxOk++;
            else {
              // tolerate flips only when the reference top-2 gap is below the error bound
              const s = [...exp].sort((a, b) => b - a);
              if (s[0] - s[1] <= 2 * effTol * Math.max(1, scale)) flips++;
            }
          }
          const ok = memOk && maxErr <= effTol * Math.max(1, scale) && argmaxOk + flips === ref.tokens.length;
          // prefill path must leave the same KV state: prefill n-1 tokens then forward last
          eng.resetKv();
          await eng.prefill(ref.tokens.slice(0, -1), 0);
          const last = ref.tokens.length - 1;
          const r2 = await eng.forward(ref.tokens[last], last);
          let e2 = 0;
          for (let j = 0; j < r2.logits.length; j++) e2 = Math.max(e2, Math.abs(r2.logits[j] - ref.logits[last][j]));
          // Multi-token burst & forwardGreedy autoregressive chain check (4 steps from token 0)
          let burstOk = true;
          if (eng.forwardBurst && eng.forwardGreedy) {
            const kSteps = Math.min(4, ref.tokens.length);
            eng.resetKv();
            const seqToks: number[] = [];
            let ct = ref.tokens[0];
            for (let sIdx = 0; sIdx < kSteps; sIdx++) {
              ct = await eng.forwardGreedy(ct, sIdx);
              seqToks.push(ct);
            }
            eng.resetKv();
            const burstToks = await eng.forwardBurst(ref.tokens[0], 0, kSteps);
            burstOk = burstToks.length === kSteps && seqToks.every((v, idx) => burstToks[idx] === v);
          }
          const pass = ok && burstOk && e2 <= effTol * Math.max(1, scale);
          log(`${pass ? 'PASS' : 'FAIL'} ${label}  max|dlogit|=${maxErr.toExponential(2)} prefill=${e2.toExponential(2)} argmax=${argmaxOk}/${ref.tokens.length}${flips ? ` (+${flips} near-tie)` : ''}`);
          results.push({ label, pass });
        } catch (e) {
          log(`FAIL ${label}  ${e instanceof Error ? e.stack : String(e)}`);
          results.push({ label, pass: false });
        } finally {
          eng?.destroy?.();
        }
      }
    }
  }
  return results;
}
