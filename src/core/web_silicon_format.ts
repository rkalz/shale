// .sil (SIL1) parser. Zero-copy: all tensors are typed-array views into the blob.
// Layout reference: docs/SIL-FORMAT.md, src/core/silicon_format.c.

export const QUANT = { FP32: 0, Q4_0: 1, T158: 2 } as const;
export const FLAG = { QKNORM: 1 << 0, VRES: 1 << 1, SOFTCAP: 1 << 2, SILU: 1 << 3 } as const;
export const SIL_MAGIC = 0x314c4953;

export interface SilConfig {
  magic: number; version: number;
  vocab: number; dModel: number; nLayers: number; nHeads: number; nKvHeads: number;
  headDim: number; dFf: number; maxSeq: number;
  ropeTheta: number; rmsEps: number;
  quant: number; tied: number; subln: number; flags: number;
  qDim: number; kvDim: number;
}

export interface SilMatrix {
  rows: number; cols: number; pcols: number; qt: number;
  f32: Float32Array | null; qs: Uint8Array | null; sc: Uint16Array | null;
}

export interface SilLayer {
  rmsAtt: Float32Array; rmsFfn: Float32Array;
  rmsSubAtt?: Float32Array; rmsSubFfn?: Float32Array;
  wq: SilMatrix; wk: SilMatrix; wv: SilMatrix; wo: SilMatrix;
  w1: SilMatrix; w3: SilMatrix; w2: SilMatrix;
}

export interface SilModel {
  cfg: SilConfig; buffer: ArrayBuffer;
  tokEmb: Float32Array; rmsFinal: Float32Array; head: SilMatrix; layers: SilLayer[];
}

export const QUANT_NAMES = ['FP32', 'Q4_0', 'T158'];

const alignUp = (v: number, a: number): number => Math.ceil(v / a) * a;

export function parseSil(input: ArrayBuffer | ArrayBufferView): SilModel {
  const buffer: ArrayBuffer = input instanceof ArrayBuffer
    ? input
    : (input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength) as ArrayBuffer);
  const dv = new DataView(buffer);
  if (buffer.byteLength < 64) throw new Error('sil: file too small');
  const i32 = (o: number): number => dv.getInt32(o, true);
  const cfg: SilConfig = {
    magic: dv.getUint32(0, true), version: dv.getUint32(4, true),
    vocab: i32(8), dModel: i32(12), nLayers: i32(16), nHeads: i32(20), nKvHeads: i32(24),
    headDim: i32(28), dFf: i32(32), maxSeq: i32(36),
    ropeTheta: dv.getFloat32(40, true), rmsEps: dv.getFloat32(44, true),
    quant: i32(48), tied: i32(52), subln: i32(56), flags: dv.getUint32(60, true),
    qDim: 0, kvDim: 0,
  };
  if (cfg.magic !== SIL_MAGIC || cfg.version !== 1) throw new Error('sil: bad magic/version');
  if (cfg.nKvHeads <= 0 || cfg.nHeads % cfg.nKvHeads) throw new Error('sil: bad head config');
  cfg.qDim = cfg.nHeads * cfg.headDim;
  cfg.kvDim = cfg.nKvHeads * cfg.headDim;

  let cur = 64;
  const f32 = (n: number): Float32Array => {
    if (cur + n * 4 > buffer.byteLength) throw new Error('sil: truncated');
    const a = new Float32Array(buffer, cur, n); cur += n * 4; return a;
  };
  const mat = (rows: number, cols: number): SilMatrix => {
    const qt = cfg.quant;
    const m: SilMatrix = { rows, cols, qt, pcols: cols, f32: null, qs: null, sc: null };
    if (qt === QUANT.FP32) { m.f32 = f32(rows * cols); return m; }
    let qb: number, sc: number;
    if (qt === QUANT.Q4_0) {
      m.pcols = alignUp(cols, 32);
      qb = alignUp(rows * (m.pcols / 2), 128); sc = alignUp(rows * (m.pcols / 32), 64);
    } else if (qt === QUANT.T158) {
      m.pcols = Math.ceil(cols / 80) * 80;
      qb = alignUp(rows * (m.pcols / 5), 128); sc = alignUp(rows, 64);
    } else throw new Error('sil: unknown quant ' + qt);
    if (cur + qb + sc * 2 > buffer.byteLength) throw new Error('sil: truncated');
    m.qs = new Uint8Array(buffer, cur, qb); cur += qb;
    m.sc = new Uint16Array(buffer, cur, sc); cur += sc * 2;
    return m;
  };

  const tokEmb = f32(cfg.vocab * cfg.dModel);
  const rmsFinal = f32(cfg.dModel);
  const head = mat(cfg.vocab, cfg.dModel);
  const layers: SilLayer[] = [];
  for (let l = 0; l < cfg.nLayers; l++) {
    const rmsAtt = f32(cfg.dModel), rmsFfn = f32(cfg.dModel);
    let rmsSubAtt: Float32Array | undefined, rmsSubFfn: Float32Array | undefined;
    if (cfg.subln) { rmsSubAtt = f32(cfg.qDim); rmsSubFfn = f32(cfg.dFf); }
    const wq = mat(cfg.qDim, cfg.dModel), wk = mat(cfg.kvDim, cfg.dModel), wv = mat(cfg.kvDim, cfg.dModel);
    const wo = mat(cfg.dModel, cfg.qDim);
    const w1 = mat(cfg.dFf, cfg.dModel), w3 = mat(cfg.dFf, cfg.dModel), w2 = mat(cfg.dModel, cfg.dFf);
    layers.push({ rmsAtt, rmsFfn, rmsSubAtt, rmsSubFfn, wq, wk, wv, wo, w1, w3, w2 });
  }
  return { cfg, buffer, tokEmb, rmsFinal, head, layers };
}

/** Applies logit soft-capping in place (if enabled) and returns the greedy argmax. */
export function softcapAndArgmax(logits: Float32Array, cfg: SilConfig): number {
  if (cfg.flags & FLAG.SOFTCAP) {
    for (let i = 0; i < logits.length; i++) logits[i] = Math.fround(30 * Math.tanh(logits[i] / 30));
  }
  let best = 0, bv = logits[0];
  for (let i = 1; i < logits.length; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
  return best;
}

/** Rope cos/sin tables [maxSeq * headDim/2], split-half, float32 rounded. */
export function ropeTables(cfg: SilConfig): { cos: Float32Array; sin: Float32Array } {
  const half = cfg.headDim / 2;
  const cos = new Float32Array(cfg.maxSeq * half), sin = new Float32Array(cfg.maxSeq * half);
  for (let p = 0; p < cfg.maxSeq; p++) {
    for (let i = 0; i < half; i++) {
      const freq = Math.fround(1 / Math.fround(Math.pow(cfg.ropeTheta, (2 * i) / cfg.headDim)));
      const ang = Math.fround(p * freq);
      cos[p * half + i] = Math.cos(ang); sin[p * half + i] = Math.sin(ang);
    }
  }
  return { cos, sin };
}
