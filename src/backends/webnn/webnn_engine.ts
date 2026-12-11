// Standalone WebNN NPU inference engine (`navigator.ml` / `MLContext({ deviceType: 'npu' })`).
// Compiles transformer layers into hardware NPU `MLGraph`s (using FP16 GEMM weights for Q4_0 / T158
// so CoreML dispatches matrix multiplies onto the Apple Neural Engine / Windows ML NPU while keeping
// RMSNorm, RoPE, QKNorm, Value-Residual, KV cache, Softmax, and residual streams in FP32).
import {
  parseSil, ropeTables, softcapAndArgmax, FLAG, QUANT,
  type SilConfig, type SilLayer, type SilMatrix, type SilModel,
} from '../../core/web_silicon_format.js';
import { DECODE_PROF_KEYS, type Engine, type ForwardResult, type ProfileResult } from '../web_backend.js';
import type { Telemetry } from '../../runtime/web_telemetry.js';
import {
  createGraphBuilder,
  type MLContext, type MLDeviceType, type MLGraph, type MLGraphBuilder, type MLOperand, type MLTensor,
} from './webnn_device.js';

// Precomputed 64K FP16 -> FP32 lookup table + 243-entry base-3 5-trit table for zero-branch unpacking
const FP16_TO_FP32 = (() => {
  const tbl = new Float32Array(65536);
  const u32 = new Uint32Array(1);
  const f32 = new Float32Array(u32.buffer);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >>> 10) & 0x1f;
    let man = h & 0x03ff;
    if (exp === 0) {
      if (man === 0) {
        u32[0] = sign >>> 0;
      } else {
        let e = -1;
        do { e++; man <<= 1; } while ((man & 0x0400) === 0);
        man &= 0x03ff;
        u32[0] = (sign | ((127 - 15 - e) << 23) | (man << 13)) >>> 0;
      }
    } else if (exp === 31) {
      u32[0] = (sign | 0x7f800000 | (man << 13)) >>> 0;
    } else {
      u32[0] = (sign | ((exp + 127 - 15) << 23) | (man << 13)) >>> 0;
    }
    tbl[h] = f32[0];
  }
  return tbl;
})();

const TRIT_UNPACK = (() => {
  const tbl = new Int8Array(256 * 5);
  for (let b = 0; b < 256; b++) {
    let code = b;
    for (let k = 0; k < 5; k++) {
      tbl[b * 5 + k] = (code % 3) - 1;
      code = (code / 3) | 0;
    }
  }
  return tbl;
})();

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

function fp32ToFp16(val: number): number {
  f32Scratch[0] = val;
  const x = u32Scratch[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const sub = (mant | 0x800000) >>> (14 - exp);
    return sign | sub;
  }
  if (exp >= 31) return sign | 0x7c00;
  const rounded = (exp << 10) + ((mant + 0x1000) >>> 13);
  return sign | (rounded >= 0x7c00 ? 0x7c00 : rounded);
}

function unpackMatrixFp16(m: SilMatrix): Uint16Array {
  const { rows, cols, pcols, qt } = m;
  const out = new Uint16Array(rows * cols);
  if (qt === QUANT.FP32) {
    const src = m.f32!;
    for (let i = 0; i < src.length; i++) out[i] = fp32ToFp16(src[i]);
    return out;
  }
  if (qt === QUANT.T158) {
    const qs = m.qs!, sc = m.sc!;
    const ng = pcols / 5;
    for (let r = 0; r < rows; r++) {
      const posSc = sc[r];
      const negSc = (posSc & 0x7fff) === 0 ? 0 : (posSc ^ 0x8000);
      const qBase = r * ng;
      const dstBase = r * cols;
      for (let g = 0; g < ng; g++) {
        const tBase = qs[qBase + g] * 5;
        const cBase = g * 5;
        const kMax = Math.min(5, cols - cBase);
        for (let k = 0; k < kMax; k++) {
          const t = TRIT_UNPACK[tBase + k];
          out[dstBase + cBase + k] = t === 0 ? 0 : (t > 0 ? posSc : negSc);
        }
      }
    }
    return out;
  }
  // QUANT.Q4_0
  const qs = m.qs!, sc = m.sc!;
  const nb = pcols / 32;
  const rowBytes = pcols / 2;
  const lut16 = new Uint16Array(16);
  for (let r = 0; r < rows; r++) {
    const qRow = r * rowBytes;
    const sRow = r * nb;
    const dstRow = r * cols;
    for (let b = 0; b < nb; b++) {
      const scale = FP16_TO_FP32[sc[sRow + b]];
      for (let q = 0; q < 16; q++) lut16[q] = fp32ToFp16((q - 8) * scale);
      const colBase = b * 32;
      const qBlk = qRow + b * 16;
      if (colBase + 32 <= cols) {
        for (let i = 0; i < 16; i++) {
          const byte = qs[qBlk + i];
          out[dstRow + colBase + 2 * i] = lut16[byte & 0x0f];
          out[dstRow + colBase + 2 * i + 1] = lut16[byte >>> 4];
        }
      } else {
        for (let i = 0; i < 16; i++) {
          const byte = qs[qBlk + i];
          const c0 = colBase + 2 * i;
          if (c0 < cols) out[dstRow + c0] = lut16[byte & 0x0f];
          if (c0 + 1 < cols) out[dstRow + c0 + 1] = lut16[byte >>> 4];
        }
      }
    }
  }
  return out;
}

function unpackMatrixFp32(m: SilMatrix): Float32Array {
  if (m.qt === QUANT.FP32) return m.f32!;
  const { rows, cols, pcols, qt } = m;
  const out = new Float32Array(rows * cols);
  if (qt === QUANT.T158) {
    const qs = m.qs!, sc = m.sc!;
    const ng = pcols / 5;
    for (let r = 0; r < rows; r++) {
      const scale = FP16_TO_FP32[sc[r]];
      const qBase = r * ng;
      const dstBase = r * cols;
      for (let g = 0; g < ng; g++) {
        const tBase = qs[qBase + g] * 5;
        const cBase = g * 5;
        const kMax = Math.min(5, cols - cBase);
        for (let k = 0; k < kMax; k++) {
          out[dstBase + cBase + k] = TRIT_UNPACK[tBase + k] * scale;
        }
      }
    }
    return out;
  }
  const qs = m.qs!, sc = m.sc!;
  const nb = pcols / 32;
  const rowBytes = pcols / 2;
  for (let r = 0; r < rows; r++) {
    const qRow = r * rowBytes;
    const sRow = r * nb;
    const dstRow = r * cols;
    for (let b = 0; b < nb; b++) {
      const scale = FP16_TO_FP32[sc[sRow + b]];
      const colBase = b * 32;
      const qBlk = qRow + b * 16;
      for (let i = 0; i < 16; i++) {
        const byte = qs[qBlk + i];
        const c0 = colBase + 2 * i;
        if (c0 < cols) out[dstRow + c0] = ((byte & 0x0f) - 8) * scale;
        if (c0 + 1 < cols) out[dstRow + c0 + 1] = ((byte >>> 4) - 8) * scale;
      }
    }
  }
  return out;
}

export interface WebNnOptions {
  /** Target WebNN device label ('cpu' | 'gpu' | 'npu', default 'npu'). */
  deviceType?: MLDeviceType;
  /** Force weight GEMM precision ('auto' uses FP32 for QUANT.FP32 and FP16 ANE/GPU/AMX GEMM for Q4_0/T158). */
  precision?: 'auto' | 'fp16' | 'fp32';
  /** Copy `token_emb` into a standalone Float32Array so the full `.sil` ArrayBuffer can be GC'd. */
  detachHostBuffer?: boolean;
}

export class WebNnEngine implements Engine {
  name = 'webnn(npu)';
  deviceType: MLDeviceType = 'npu';
  npuBytes = 0;
  tel?: Telemetry;
  context!: MLContext;
  cfg!: SilConfig;
  tokEmb!: Float32Array;
  useFp16Gemm = true;

  private layerGraphs: MLGraph[] = [];
  private headGraph!: MLGraph;
  private rcosTable!: Float32Array;
  private rsinTable!: Float32Array;
  private maskScratch!: Float32Array;
  private wMaskScratch!: Float32Array;
  private lastWMaskPos = -1;

  private xA!: MLTensor;
  private xB!: MLTensor;
  private rcosT!: MLTensor;
  private rsinT!: MLTensor;
  private maskT!: MLTensor;
  private wMaskT!: MLTensor;
  private v0T: MLTensor | null = null;
  private logitsT!: MLTensor;
  private kc: MLTensor[] = [];
  private vc: MLTensor[] = [];
  private spareK!: MLTensor;
  private spareV!: MLTensor;
  private allocatedTensors: MLTensor[] = [];

  static async create(context: MLContext, sil: ArrayBuffer | SilModel, opts: WebNnOptions = {}): Promise<WebNnEngine> {
    const self = new WebNnEngine();
    self.context = context;
    self.deviceType = opts.deviceType ?? 'npu';
    self.name = `webnn(${self.deviceType})`;
    const model = 'cfg' in sil ? sil : parseSil(sil);
    const cfg = self.cfg = model.cfg;
    self.tokEmb = model.tokEmb;

    const lim = context.opSupportLimits?.();
    let hwSupportsF16 = lim?.gemm?.a?.dataTypes ? lim.gemm.a.dataTypes.includes('float16') : true;
    if (hwSupportsF16 && cfg.quant !== QUANT.FP32 && (opts.precision ?? 'auto') !== 'fp32') {
      try {
        const pbd = createGraphBuilder(context);
        const px = pbd.input('x', { dataType: 'float32', shape: [1, 2] });
        const pw = pbd.constant({ dataType: 'float16', shape: [2, 2] }, new Uint16Array([0x3c00, 0, 0, 0x3c00]));
        const py = pbd.cast(pbd.gemm(pbd.cast(px, 'float16'), pw, { bTranspose: true }), 'float32');
        const pg = await pbd.build({ y: py });
        pg.destroy?.();
      } catch {
        hwSupportsF16 = false;
      }
    }
    const reqPrec = opts.precision ?? 'auto';
    self.useFp16Gemm = reqPrec === 'fp16'
      ? hwSupportsF16
      : reqPrec === 'fp32'
        ? false
        : (cfg.quant !== QUANT.FP32 && hwSupportsF16);

    const rt = ropeTables(cfg);
    self.rcosTable = rt.cos;
    self.rsinTable = rt.sin;
    self.maskScratch = new Float32Array(cfg.maxSeq);
    self.wMaskScratch = new Float32Array(cfg.maxSeq);

    await self.allocateTensors();
    await self.compileGraphs(model);
    if (opts.detachHostBuffer) self.detachHostBuffer();
    return self;
  }

  private async mkTensor(shape: readonly number[], dataType: 'float32' | 'int32' = 'float32', readable = false, writable = false): Promise<MLTensor> {
    const elemBytes = 4;
    const bytes = shape.reduce((a, b) => a * b, 1) * elemBytes;
    const t = await this.context.createTensor({ dataType, shape, readable, writable });
    this.allocatedTensors.push(t);
    this.npuBytes += bytes;
    return t;
  }

  private async allocateTensors(): Promise<void> {
    const c = this.cfg;
    const half = c.headDim / 2;
    this.xA = await this.mkTensor([1, c.dModel], 'float32', true, true);
    this.xB = await this.mkTensor([1, c.dModel], 'float32', true, true);
    this.rcosT = await this.mkTensor([1, half], 'float32', false, true);
    this.rsinT = await this.mkTensor([1, half], 'float32', false, true);
    this.maskT = await this.mkTensor([1, 1, c.maxSeq], 'float32', false, true);
    this.wMaskT = await this.mkTensor([1, c.maxSeq, 1], 'float32', false, true);
    if (c.flags & FLAG.VRES) {
      this.v0T = await this.mkTensor([c.nKvHeads, 1, c.headDim], 'float32', false, true);
    }
    this.logitsT = await this.mkTensor([1, c.vocab], 'float32', true, false);

    const kvShape = [c.nKvHeads, c.maxSeq, c.headDim] as const;
    for (let l = 0; l < c.nLayers; l++) {
      this.kc.push(await this.mkTensor(kvShape, 'float32', false, true));
      this.vc.push(await this.mkTensor(kvShape, 'float32', false, true));
    }
    // Single shared ping-pong spare KV tensor pair rotated across all layers (zero copy, +1/N memory)
    this.spareK = await this.mkTensor(kvShape, 'float32', false, true);
    this.spareV = await this.mkTensor(kvShape, 'float32', false, true);
  }

  private linearOp(bd: MLGraphBuilder, xF32: MLOperand, m: SilMatrix): MLOperand {
    if (this.useFp16Gemm) {
      const w16 = unpackMatrixFp16(m);
      this.npuBytes += w16.byteLength;
      const wConst = bd.constant({ dataType: 'float16', shape: [m.rows, m.cols] }, w16);
      const y16 = bd.gemm(bd.cast(xF32, 'float16'), wConst, { bTranspose: true });
      return bd.cast(y16, 'float32');
    }
    const w32 = unpackMatrixFp32(m);
    this.npuBytes += w32.byteLength;
    const wConst = bd.constant({ dataType: 'float32', shape: [m.rows, m.cols] }, w32);
    return bd.gemm(xF32, wConst, { bTranspose: true });
  }

  private rmsNormOp(bd: MLGraphBuilder, x: MLOperand, weight: Float32Array | null, lastAxis: number, epsConst: MLOperand): MLOperand {
    const x2 = bd.mul(x, x);
    const mean = bd.reduceMean(x2, { axes: [lastAxis], keepDimensions: true });
    const denom = bd.sqrt(bd.add(mean, epsConst));
    const normed = bd.div(x, denom);
    if (!weight) return normed;
    this.npuBytes += weight.byteLength;
    const wConst = bd.constant({ dataType: 'float32', shape: [1, weight.length] }, weight);
    return bd.mul(normed, wConst);
  }

  private buildLayerGraph(layerIdx: number, L: SilLayer): Promise<MLGraph> {
    const c = this.cfg;
    const half = c.headDim / 2;
    const kvMul = c.nHeads / c.nKvHeads;
    const vres = !!(c.flags & FLAG.VRES);
    const qknorm = !!(c.flags & FLAG.QKNORM);
    const silu = !!(c.flags & FLAG.SILU);

    const bd = createGraphBuilder(this.context);
    const epsConst = bd.constant({ dataType: 'float32', shape: [1, 1] }, new Float32Array([c.rmsEps]));
    const invSqrtHd = bd.constant(
      { dataType: 'float32', shape: [1, 1, 1] },
      new Float32Array([1 / Math.fround(Math.sqrt(c.headDim))]),
    );

    const oneConst = bd.constant({ dataType: 'float32', shape: [1, 1, 1] }, new Float32Array([1.0]));

    const xIn = bd.input('x', { dataType: 'float32', shape: [1, c.dModel] });
    const rcos = bd.input('rcos', { dataType: 'float32', shape: [1, half] });
    const rsin = bd.input('rsin', { dataType: 'float32', shape: [1, half] });
    const mask = bd.input('mask', { dataType: 'float32', shape: [1, 1, c.maxSeq] });
    const wMask = bd.input('wMask', { dataType: 'float32', shape: [1, c.maxSeq, 1] });
    const kcIn = bd.input('kc', { dataType: 'float32', shape: [c.nKvHeads, c.maxSeq, c.headDim] });
    const vcIn = bd.input('vc', { dataType: 'float32', shape: [c.nKvHeads, c.maxSeq, c.headDim] });

    // 1. Attention RMSNorm + Q/K/V projections
    const xn = this.rmsNormOp(bd, xIn, L.rmsAtt, 1, epsConst);
    const qProj = this.linearOp(bd, xn, L.wq);
    const kProj = this.linearOp(bd, xn, L.wk);
    const vProj = this.linearOp(bd, xn, L.wv);

    // 2. Split-half RoPE + optional per-head QKNorm
    const applyRope = (proj: MLOperand, nh: number): MLOperand => {
      const h = bd.reshape(proj, [nh, c.headDim]);
      const h0 = bd.slice(h, [0, 0], [nh, half]);
      const h1 = bd.slice(h, [0, half], [nh, half]);
      const r0 = bd.sub(bd.mul(h0, rcos), bd.mul(h1, rsin));
      const r1 = bd.add(bd.mul(h0, rsin), bd.mul(h1, rcos));
      const rot = bd.concat([r0, r1], 1);
      return qknorm ? this.rmsNormOp(bd, rot, null, 1, epsConst) : rot;
    };
    const qRot = applyRope(qProj, c.nHeads);
    const kRot = applyRope(kProj, c.nKvHeads);

    // 3. Value-Residual + portable 1-hot broadcast KV cache update (works across CoreML/ANE, TFLite/XNNPACK & DirectML)
    let vUpd = bd.reshape(vProj, [c.nKvHeads, 1, c.headDim]);
    let v0Out: MLOperand | undefined;
    if (vres) {
      if (layerIdx === 0) {
        v0Out = vUpd;
      } else {
        const v0In = bd.input('v0', { dataType: 'float32', shape: [c.nKvHeads, 1, c.headDim] });
        const halfC = bd.constant({ dataType: 'float32', shape: [1, 1, 1] }, new Float32Array([0.5]));
        vUpd = bd.mul(bd.add(vUpd, v0In), halfC);
      }
    }
    const keepMask = bd.sub(oneConst, wMask);
    const kUpd = bd.reshape(kRot, [c.nKvHeads, 1, c.headDim]);
    const kcOut = bd.add(bd.mul(kcIn, keepMask), bd.mul(kUpd, wMask));
    const vcOut = bd.add(bd.mul(vcIn, keepMask), bd.mul(vUpd, wMask));

    // 4. Batched 3D Grouped-Query Attention: [nKvHeads, kvMul, headDim] @ [nKvHeads, headDim, maxSeq]
    const q3d = bd.reshape(qRot, [c.nKvHeads, kvMul, c.headDim]);
    const kTrans = bd.transpose(kcOut, { permutation: [0, 2, 1] });
    const scores = bd.add(bd.mul(bd.matmul(q3d, kTrans), invSqrtHd), mask);
    const probs = bd.softmax(scores, 2);
    const att3d = bd.matmul(probs, vcOut);
    let ao = bd.reshape(att3d, [1, c.qDim]);
    if (c.subln) {
      ao = this.rmsNormOp(bd, ao, L.rmsSubAtt!, 1, epsConst);
    }
    const xMid = bd.add(xIn, this.linearOp(bd, ao, L.wo));

    // 5. FFN (ReLU^2-GLU or SwiGLU, + optional SubLN)
    const xf = this.rmsNormOp(bd, xMid, L.rmsFfn, 1, epsConst);
    const h1 = this.linearOp(bd, xf, L.w1);
    const h3 = this.linearOp(bd, xf, L.w3);
    let gate: MLOperand;
    if (silu) {
      gate = bd.mul(h1, bd.sigmoid(h1));
    } else {
      const r = bd.relu(h1);
      gate = bd.mul(r, r);
    }
    let h = bd.mul(gate, h3);
    if (c.subln) {
      h = this.rmsNormOp(bd, h, L.rmsSubFfn!, 1, epsConst);
    }
    const xOut = bd.add(xMid, this.linearOp(bd, h, L.w2));

    const outputs: Record<string, MLOperand> = { xOut, kcOut, vcOut };
    if (v0Out) outputs.v0Out = v0Out;
    return bd.build(outputs);
  }

  private buildHeadGraph(model: SilModel): Promise<MLGraph> {
    const c = this.cfg;
    const bd = createGraphBuilder(this.context);
    const epsConst = bd.constant({ dataType: 'float32', shape: [1, 1] }, new Float32Array([c.rmsEps]));
    const xIn = bd.input('x', { dataType: 'float32', shape: [1, c.dModel] });
    const xn = this.rmsNormOp(bd, xIn, model.rmsFinal, 1, epsConst);
    const logits = this.linearOp(bd, xn, model.head);
    return bd.build({ logits });
  }

  private async compileGraphs(model: SilModel): Promise<void> {
    const nL = this.cfg.nLayers;
    const inBrowserMain = typeof document !== 'undefined';
    // Compile in sliding 4-layer batches to cap temporary unpacked weight memory while saturating CoreML threads
    const BATCH = 4;
    this.layerGraphs = new Array<MLGraph>(nL);
    for (let base = 0; base < nL; base += BATCH) {
      const end = Math.min(nL, base + BATCH);
      const batchPromises: Promise<MLGraph>[] = [];
      for (let l = base; l < end; l++) {
        batchPromises.push(this.buildLayerGraph(l, model.layers[l]));
      }
      const built = await Promise.all(batchPromises);
      for (let i = 0; i < built.length; i++) this.layerGraphs[base + i] = built[i];
      if (inBrowserMain && end < nL) await new Promise((r) => setTimeout(r, 0));
    }
    this.headGraph = await this.buildHeadGraph(model);
  }

  detachHostBuffer(sharedTokEmb?: Float32Array): Float32Array {
    if (sharedTokEmb) {
      this.tokEmb = sharedTokEmb;
      return this.tokEmb;
    }
    if (this.tokEmb.byteOffset !== 0 || this.tokEmb.buffer.byteLength !== this.tokEmb.byteLength) {
      this.tokEmb = this.tokEmb.slice();
    }
    return this.tokEmb;
  }

  resetKv(): void {
    const c = this.cfg;
    const zeroKv = new Float32Array(c.nKvHeads * c.maxSeq * c.headDim);
    for (let l = 0; l < c.nLayers; l++) {
      this.context.writeTensor(this.kc[l], zeroKv);
      this.context.writeTensor(this.vc[l], zeroKv);
    }
    this.context.writeTensor(this.spareK, zeroKv);
    this.context.writeTensor(this.spareV, zeroKv);
    if (this.v0T) {
      this.context.writeTensor(this.v0T, new Float32Array(c.nKvHeads * c.headDim));
    }
  }

  destroy(): void {
    for (const g of this.layerGraphs) {
      try { g.destroy?.(); } catch { /* ignore */ }
    }
    this.layerGraphs.length = 0;
    try { this.headGraph?.destroy?.(); } catch { /* ignore */ }
    this.headGraph = null as unknown as MLGraph;
    for (const t of this.allocatedTensors) {
      try { t.destroy(); } catch { /* ignore */ }
    }
    this.allocatedTensors.length = 0;
    this.kc.length = 0;
    this.vc.length = 0;
    this.npuBytes = 0;
  }

  private embed(token: number): Float32Array {
    const c = this.cfg;
    if (token < 0 || token >= c.vocab) token = 0;
    return this.tokEmb.subarray(token * c.dModel, (token + 1) * c.dModel);
  }

  private writeStepInputs(token: number, pos: number, xDst: MLTensor): void {
    const c = this.cfg;
    const p = Math.min(Math.max(pos, 0), c.maxSeq - 1);
    const half = c.headDim / 2;
    this.context.writeTensor(xDst, this.embed(token));
    this.context.writeTensor(this.rcosT, this.rcosTable.subarray(p * half, (p + 1) * half));
    this.context.writeTensor(this.rsinT, this.rsinTable.subarray(p * half, (p + 1) * half));
    const mask = this.maskScratch;
    for (let t = 0; t < c.maxSeq; t++) mask[t] = t <= p ? 0.0 : -1e9;
    this.context.writeTensor(this.maskT, mask);
    if (this.lastWMaskPos >= 0 && this.lastWMaskPos < c.maxSeq) this.wMaskScratch[this.lastWMaskPos] = 0.0;
    this.wMaskScratch[p] = 1.0;
    this.lastWMaskPos = p;
    this.context.writeTensor(this.wMaskT, this.wMaskScratch);
  }

  private dispatchLayers(token: number, pos: number): MLTensor {
    const vres = !!(this.cfg.flags & FLAG.VRES);
    let xCur = this.xA;
    let xNext = this.xB;
    this.writeStepInputs(token, pos, xCur);

    for (let l = 0; l < this.cfg.nLayers; l++) {
      const inputs: Record<string, MLTensor> = {
        x: xCur,
        rcos: this.rcosT,
        rsin: this.rsinT,
        mask: this.maskT,
        wMask: this.wMaskT,
        kc: this.kc[l],
        vc: this.vc[l],
      };
      const outputs: Record<string, MLTensor> = {
        xOut: xNext,
        kcOut: this.spareK,
        vcOut: this.spareV,
      };
      if (vres) {
        if (l === 0) outputs.v0Out = this.v0T!;
        else inputs.v0 = this.v0T!;
      }
      this.context.dispatch(this.layerGraphs[l], inputs, outputs);

      // Zero-copy pointer swap for hidden state and layer `l` KV cache
      const tmpX = xCur; xCur = xNext; xNext = tmpX;
      const prevK = this.kc[l]; this.kc[l] = this.spareK; this.spareK = prevK;
      const prevV = this.vc[l]; this.vc[l] = this.spareV; this.spareV = prevV;
    }
    return xCur;
  }

  async warm(): Promise<void> {
    await this.forward(0, 0);
    this.resetKv();
  }

  async forward(token: number, pos: number): Promise<ForwardResult> {
    const t0 = performance.now();
    const xFinal = this.dispatchLayers(token, pos);
    this.context.dispatch(this.headGraph, { x: xFinal }, { logits: this.logitsT });
    const tQueued = performance.now();
    const raw = await this.context.readTensor(this.logitsT);
    const tRead = performance.now();
    const logits = new Float32Array(raw);
    const tok = softcapAndArgmax(logits, this.cfg);
    const tDone = performance.now();
    if (this.tel) {
      this.tel.gauge('webnn.host_cpu_ms', (tQueued - t0) + (tDone - tRead));
      this.tel.gauge('webnn.device_ms', Math.max(0, tRead - tQueued));
    }
    return { token: tok, logits };
  }

  async prefill(tokens: ArrayLike<number>, start = 0): Promise<void> {
    if (tokens.length === 0) return;
    if (start + tokens.length > this.cfg.maxSeq) throw new Error('webnn: prefill beyond max_seq_len');
    const t0 = performance.now();
    let lastX = this.xA;
    for (let i = 0; i < tokens.length; i++) {
      lastX = this.dispatchLayers(tokens[i], start + i);
    }
    const tQueued = performance.now();
    // Single end-of-prefill fence via 1D hidden-state readback
    await this.context.readTensor(lastX);
    const tRead = performance.now();
    if (this.tel) {
      this.tel.gauge('webnn.host_cpu_ms', tQueued - t0);
      this.tel.gauge('webnn.device_ms', Math.max(0, tRead - tQueued));
    }
  }

  async profileToken(token: number, pos: number): Promise<ProfileResult> {
    const c = this.cfg;
    const vres = !!(c.flags & FLAG.VRES);
    let xCur = this.xA;
    let xNext = this.xB;

    const tEmb0 = performance.now();
    this.writeStepInputs(token, pos, xCur);
    const embMs = performance.now() - tEmb0;

    const perLayer: number[] = [];
    let layersTotalMs = 0;
    for (let l = 0; l < c.nLayers; l++) {
      const inputs: Record<string, MLTensor> = {
        x: xCur, rcos: this.rcosT, rsin: this.rsinT, mask: this.maskT, wMask: this.wMaskT,
        kc: this.kc[l], vc: this.vc[l],
      };
      const outputs: Record<string, MLTensor> = { xOut: xNext, kcOut: this.spareK, vcOut: this.spareV };
      if (vres) {
        if (l === 0) outputs.v0Out = this.v0T!;
        else inputs.v0 = this.v0T!;
      }
      const tl0 = performance.now();
      this.context.dispatch(this.layerGraphs[l], inputs, outputs);
      await this.context.readTensor(xNext);
      const lMs = performance.now() - tl0;
      perLayer.push(lMs);
      layersTotalMs += lMs;

      const tmpX = xCur; xCur = xNext; xNext = tmpX;
      const prevK = this.kc[l]; this.kc[l] = this.spareK; this.spareK = prevK;
      const prevV = this.vc[l]; this.vc[l] = this.spareV; this.spareV = prevV;
    }

    const th0 = performance.now();
    this.context.dispatch(this.headGraph, { x: xCur }, { logits: this.logitsT });
    const raw = await this.context.readTensor(this.logitsT);
    const lmhMs = performance.now() - th0;

    const ta0 = performance.now();
    softcapAndArgmax(new Float32Array(raw), c);
    const argMs = performance.now() - ta0;

    // Attribute fused NPU layer-graph latency across canonical Shale 10-bucket keys by op weight share
    const qkvW = c.dModel * (c.qDim + 2 * c.kvDim);
    const woW = c.qDim * c.dModel;
    const ffnW = 2 * c.dModel * c.dFf;
    const w2W = c.dFf * c.dModel;
    const totW = Math.max(1, qkvW + woW + ffnW + w2W);
    const matShare = layersTotalMs * 0.90;
    const miscShare = layersTotalMs * 0.10;

    const byKind: Record<string, { ms: number; count: number }> = {};
    for (const k of DECODE_PROF_KEYS) byKind[k] = { ms: 0, count: 0 };
    byKind.Emb = { ms: embMs, count: 1 };
    byKind.RMS = { ms: miscShare * 0.25, count: c.nLayers * (2 + (c.subln ? 2 : 0)) + 1 };
    byKind.Wqkv = { ms: matShare * (qkvW / totW), count: c.nLayers };
    byKind.RoPE = { ms: miscShare * 0.30, count: c.nLayers };
    byKind.Attn = { ms: miscShare * 0.45, count: c.nLayers };
    byKind.Wo = { ms: matShare * (woW / totW), count: c.nLayers };
    byKind.FFN = { ms: matShare * (ffnW / totW), count: c.nLayers };
    byKind.W2 = { ms: matShare * (w2W / totW), count: c.nLayers };
    byKind.LMH = { ms: lmhMs, count: 1 };
    byKind.Arg = { ms: argMs, count: 1 };

    const total = embMs + layersTotalMs + lmhMs + argMs;
    return {
      method: `webnn-${this.deviceType}-${this.useFp16Gemm ? 'fp16' : 'fp32'}`,
      byKind,
      perLayer,
      totalMs: total,
      gpuMs: layersTotalMs + lmhMs,
      cpuMs: embMs + argMs,
    };
  }
}
