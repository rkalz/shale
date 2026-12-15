// Parity harness: compares web engines against logits produced by the native portable
// scalar backend (scripts/web/gen_reference.c). Platform-agnostic: the host supplies engines
// (Node: wasm only; browser with WebGPU: wasm + webgpu + hybrid, plus Wave 6 KV-FP16, B=16 batched prefill,
// hd=128 Online FlashDecoding, SilByteSource streaming, and maxStorageBufferBindingSize row-chunking).
import {
  createSyntheticSil, FLAG, parseSil, QUANT, silSourceFromBuffer, type SilInput,
} from '../core/web_silicon_format.js';
import { isWebNnBackend, type Backend, type Engine, type EngineFactory, type HybridSplit } from '../backends/web_backend.js';
import { Telemetry } from '../runtime/web_telemetry.js';

export const CASES = ['fp32', 'q4', 't158', 't158_subln', 'q4_silu', 't158_odd'];

interface Ref { tokens: number[]; argmax: number[]; logits: number[][] }
export interface ParityResult { label: string; pass: boolean }

export interface Wave6EngineOverrides {
  split?: HybridSplit;
  kvFp16?: boolean | 'auto';
  maxBindingBytes?: number;
  telemetry?: Telemetry;
}

export interface ParityOptions {
  load(rel: string, kind: 'buffer'): Promise<ArrayBuffer>;
  load(rel: string, kind: 'json'): Promise<Ref>;
  createEngine: EngineFactory;
  /** Optional extended factory enabling Wave 6 KV-FP16 & split-binding (`row_off`) parity verification. */
  createWave6Engine?: (backend: Backend, sil: SilInput, opts: Wave6EngineOverrides) => Promise<Engine>;
  backends?: Backend[];
  tol?: number;
  log?: (line: string) => void;
}

export async function runParity(o: ParityOptions): Promise<ParityResult[]> {
  const { load, createEngine, createWave6Engine, backends = ['wasm'], tol = 2e-3, log = console.log } = o;
  const results: ParityResult[] = [];
  const silMap = new Map<string, ArrayBuffer>();
  const refMap = new Map<string, Ref>();

  for (const name of CASES) {
    const sil = await load(`${name}.sil`, 'buffer');
    const ref = await load(`${name}.ref.json`, 'json');
    silMap.set(name, sil);
    refMap.set(name, ref);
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

          // Multi-chunk B=16 batched prefill check (20 tokens = 16 + 3 prefill + 1 decode; max_seq=32)
          let batch20Err = 0;
          if (backend === 'webgpu' && (name === 'fp32' || name === 'q4_silu' || name === 't158_subln')) {
            const tok20 = Array.from({ length: 20 }, (_, idx) => ref.tokens[idx % ref.tokens.length]);
            eng.resetKv();
            let seqLast!: Float32Array;
            for (let idx = 0; idx < tok20.length; idx++) {
              seqLast = (await eng.forward(tok20[idx], idx)).logits;
            }
            eng.resetKv();
            await eng.prefill(tok20.slice(0, 19), 0);
            const batLast = (await eng.forward(tok20[19], 19)).logits;
            for (let j = 0; j < batLast.length; j++) {
              batch20Err = Math.max(batch20Err, Math.abs(batLast[j] - seqLast[j]));
            }
          }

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
          const pass = ok && burstOk
            && e2 <= effTol * Math.max(1, scale)
            && batch20Err <= effTol * Math.max(1, scale);
          log(`${pass ? 'PASS' : 'FAIL'} ${label}  max|dlogit|=${maxErr.toExponential(2)} prefill=${e2.toExponential(2)}${batch20Err > 0 ? ` batch20=${batch20Err.toExponential(2)}` : ''} argmax=${argmaxOk}/${ref.tokens.length}${flips ? ` (+${flips} near-tie)` : ''}`);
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

  // ---- Wave 6: SilByteSource Layer-by-Layer Streaming Parity ----
  const streamBackends = backends.filter((b) => b === 'wasm' || b === 'webgpu' || b === 'hybrid');
  for (const name of ['q4_silu', 't158_subln']) {
    const sil = silMap.get(name)!;
    const ref = refMap.get(name)!;
    for (const bk of streamBackends) {
      const split: HybridSplit | undefined = bk === 'hybrid' ? 1 : undefined;
      const label = `${name}/${bk}-stream${split !== undefined ? '@' + split : ''}`;
      let eng: Engine | null = null;
      try {
        eng = await createEngine(bk, silSourceFromBuffer(sil), split);
        eng.resetKv();
        let maxErr = 0, scale = 1;
        for (let i = 0; i < ref.tokens.length; i++) {
          const r = await eng.forward(ref.tokens[i], i);
          const exp = ref.logits[i];
          for (let j = 0; j < exp.length; j++) {
            maxErr = Math.max(maxErr, Math.abs(r.logits[j] - exp[j]));
            scale = Math.max(scale, Math.abs(exp[j]));
          }
        }
        const pass = maxErr <= tol * scale;
        log(`${pass ? 'PASS' : 'FAIL'} ${label}  max|dlogit|=${maxErr.toExponential(2)}`);
        results.push({ label, pass });
      } catch (e) {
        log(`FAIL ${label}  ${e instanceof Error ? e.stack : String(e)}`);
        results.push({ label, pass: false });
      } finally {
        eng?.destroy?.();
      }
    }
  }

  // ---- Wave 6: Online FlashDecoding hd=128 (Llama-3.2-3B head_dim) + Batched Prefill Parity ----
  if (backends.includes('webgpu') && backends.includes('wasm')) {
    const label = 'hd128_q4_silu/webgpu-flashdecode';
    let wasmEng: Engine | null = null;
    let gpuEng: Engine | null = null;
    try {
      const sil128 = createSyntheticSil({
        vocab: 128, dModel: 256, nLayers: 2, nHeads: 2, nKvHeads: 1, headDim: 128, dFf: 512, maxSeq: 32,
        quant: QUANT.Q4_0, flags: FLAG.SILU, seed: 60128,
      });
      const toks = Array.from({ length: 20 }, (_, i) => 1 + ((i * 19 + 7) % 126));
      wasmEng = await createEngine('wasm', sil128);
      gpuEng = await createEngine('webgpu', sil128);
      let maxErr = 0, scale = 1;
      for (let i = 0; i < toks.length; i++) {
        const rw = await wasmEng.forward(toks[i], i);
        const rg = await gpuEng.forward(toks[i], i);
        for (let j = 0; j < rw.logits.length; j++) {
          maxErr = Math.max(maxErr, Math.abs(rg.logits[j] - rw.logits[j]));
          scale = Math.max(scale, Math.abs(rw.logits[j]));
        }
      }
      gpuEng.resetKv();
      await gpuEng.prefill(toks.slice(0, 19), 0);
      const rgBatch = await gpuEng.forward(toks[19], 19);
      wasmEng.resetKv();
      await wasmEng.prefill(toks.slice(0, 19), 0);
      const rwBatch = await wasmEng.forward(toks[19], 19);
      let batchErr = 0;
      for (let j = 0; j < rwBatch.logits.length; j++) {
        batchErr = Math.max(batchErr, Math.abs(rgBatch.logits[j] - rwBatch.logits[j]));
      }
      const pass = maxErr <= tol * scale && batchErr <= tol * scale;
      log(`${pass ? 'PASS' : 'FAIL'} ${label}  max|dlogit|=${maxErr.toExponential(2)} batch20=${batchErr.toExponential(2)}`);
      results.push({ label, pass });
    } catch (e) {
      log(`FAIL ${label}  ${e instanceof Error ? e.stack : String(e)}`);
      results.push({ label, pass: false });
    } finally {
      wasmEng?.destroy?.();
      gpuEng?.destroy?.();
    }
  }

  // ---- Wave 6: KV-FP16 (Decode + B=16 Prefill + Hybrid FP16<->FP32 Migration) & Split-Binding (`row_off`) ----
  if (createWave6Engine && backends.includes('webgpu')) {
    const kvTol = Math.max(tol, 1.5e-2);
    for (const name of ['q4_silu', 't158_subln']) {
      const sil = silMap.get(name)!;
      const ref = refMap.get(name)!;
      const nL = parseSil(sil).cfg.nLayers;

      // 1) Pure WebGPU KV-FP16 (decode + 20-token B=16 batched prefill)
      {
        const label = `${name}/webgpu-kvfp16`;
        let eng: Engine | null = null;
        try {
          eng = await createWave6Engine('webgpu', sil, { kvFp16: true });
          eng.resetKv();
          let maxErr = 0, scale = 1;
          for (let i = 0; i < ref.tokens.length; i++) {
            const r = await eng.forward(ref.tokens[i], i);
            const exp = ref.logits[i];
            for (let j = 0; j < exp.length; j++) {
              maxErr = Math.max(maxErr, Math.abs(r.logits[j] - exp[j]));
              scale = Math.max(scale, Math.abs(exp[j]));
            }
          }
          const tok20 = Array.from({ length: 20 }, (_, idx) => ref.tokens[idx % ref.tokens.length]);
          eng.resetKv();
          let seqLast!: Float32Array;
          for (let idx = 0; idx < tok20.length; idx++) seqLast = (await eng.forward(tok20[idx], idx)).logits;
          eng.resetKv();
          await eng.prefill(tok20.slice(0, 19), 0);
          const batLast = (await eng.forward(tok20[19], 19)).logits;
          let batchErr = 0;
          for (let j = 0; j < batLast.length; j++) batchErr = Math.max(batchErr, Math.abs(batLast[j] - seqLast[j]));
          const pass = maxErr <= kvTol * scale && batchErr <= tol * scale;
          log(`${pass ? 'PASS' : 'FAIL'} ${label}  max|dlogit|=${maxErr.toExponential(2)} batch20=${batchErr.toExponential(2)}`);
          results.push({ label, pass });
        } catch (e) {
          log(`FAIL ${label}  ${e instanceof Error ? e.stack : String(e)}`);
          results.push({ label, pass: false });
        } finally {
          eng?.destroy?.();
        }
      }

      // 2) Hybrid KV-FP16 <-> WASM FP32 Bidirectional Live KV Migration
      if (backends.includes('hybrid')) {
        const sched = [nL, 0, 1, nL, 0, nL];
        const label = `${name}/hybrid-kvfp16@sched[${sched.join(',')}]`;
        let eng: Engine | null = null;
        try {
          eng = await createWave6Engine('hybrid', sil, { split: sched, kvFp16: true });
          eng.resetKv();
          let maxErr = 0, scale = 1;
          for (let i = 0; i < ref.tokens.length; i++) {
            const r = await eng.forward(ref.tokens[i], i);
            const exp = ref.logits[i];
            for (let j = 0; j < exp.length; j++) {
              maxErr = Math.max(maxErr, Math.abs(r.logits[j] - exp[j]));
              scale = Math.max(scale, Math.abs(exp[j]));
            }
          }
          const pass = maxErr <= kvTol * scale;
          log(`${pass ? 'PASS' : 'FAIL'} ${label}  max|dlogit|=${maxErr.toExponential(2)}`);
          results.push({ label, pass });
        } catch (e) {
          log(`FAIL ${label}  ${e instanceof Error ? e.stack : String(e)}`);
          results.push({ label, pass: false });
        } finally {
          eng?.destroy?.();
        }
      }
    }

    // 3) Split-binding (`maxBindingBytes` < lm_head) multi-chunk `row_off` parity across FP32, Q4_0 SwiGLU, and T158
    const chunkCaps: [string, number][] = [['fp32', 36864], ['q4_silu', 10240], ['t158_odd', 6144]];
    for (const [name, capBytes] of chunkCaps) {
      const sil = silMap.get(name)!;
      const ref = refMap.get(name)!;
      const label = `${name}/webgpu-rowchunk`;
      let eng: Engine | null = null;
      try {
        eng = await createWave6Engine('webgpu', sil, { maxBindingBytes: capBytes });
        eng.resetKv();
        let maxErr = 0, scale = 1;
        for (let i = 0; i < ref.tokens.length; i++) {
          const r = await eng.forward(ref.tokens[i], i);
          const exp = ref.logits[i];
          for (let j = 0; j < exp.length; j++) {
            maxErr = Math.max(maxErr, Math.abs(r.logits[j] - exp[j]));
            scale = Math.max(scale, Math.abs(exp[j]));
          }
        }
        eng.resetKv();
        await eng.prefill(ref.tokens.slice(0, -1), 0);
        const lastIdx = ref.tokens.length - 1;
        const rPre = await eng.forward(ref.tokens[lastIdx], lastIdx);
        let preErr = 0;
        for (let j = 0; j < rPre.logits.length; j++) preErr = Math.max(preErr, Math.abs(rPre.logits[j] - ref.logits[lastIdx][j]));
        const pass = maxErr <= tol * scale && preErr <= tol * scale;
        log(`${pass ? 'PASS' : 'FAIL'} ${label}  max|dlogit|=${maxErr.toExponential(2)} prefill=${preErr.toExponential(2)}`);
        results.push({ label, pass });
      } catch (e) {
        log(`FAIL ${label}  ${e instanceof Error ? e.stack : String(e)}`);
        results.push({ label, pass: false });
      } finally {
        eng?.destroy?.();
      }
    }
  }

  return results;
}
