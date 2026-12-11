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

export interface SilLayout {
  headerBytes: 64;
  embOffset: number;
  embBytes: number;
  headOffset: number;
  headBytes: number;
  layersOffset: number;
  layerBytes: number;
  totalBytes: number;
}

/** Exact byte size of a serialized matrix in SIL1 format (matches `take_mat` in `wasm_engine.c`). */
export function silMatrixBytes(rows: number, cols: number, quant: number): number {
  if (quant === QUANT.FP32) return rows * cols * 4;
  if (quant === QUANT.Q4_0) {
    const pcols = alignUp(cols, 32);
    const qb = alignUp(rows * (pcols / 2), 128);
    const sc = alignUp(rows * (pcols / 32), 64);
    return qb + sc * 2;
  }
  if (quant === QUANT.T158) {
    const pcols = Math.ceil(cols / 80) * 80;
    const qb = alignUp(rows * (pcols / 5), 128);
    const sc = alignUp(rows, 64);
    return qb + sc * 2;
  }
  throw new Error('sil: unknown quant ' + quant);
}

/** Deterministic byte offsets and section lengths of a `.sil` file from its 64-byte `SilConfig` header. */
export function silLayout(cfg: SilConfig): SilLayout {
  const qDim = cfg.nHeads * cfg.headDim;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const headerBytes = 64 as const;
  const embOffset = headerBytes;
  const embBytes = cfg.vocab * cfg.dModel * 4;
  const headOffset = embOffset + embBytes;
  const headBytes = cfg.dModel * 4 + silMatrixBytes(cfg.vocab, cfg.dModel, cfg.quant);
  const layersOffset = headOffset + headBytes;
  const normBytes = (2 * cfg.dModel + (cfg.subln ? qDim + cfg.dFf : 0)) * 4;
  const layerMatBytes =
    silMatrixBytes(qDim, cfg.dModel, cfg.quant) +
    2 * silMatrixBytes(kvDim, cfg.dModel, cfg.quant) +
    silMatrixBytes(cfg.dModel, qDim, cfg.quant) +
    2 * silMatrixBytes(cfg.dFf, cfg.dModel, cfg.quant) +
    silMatrixBytes(cfg.dModel, cfg.dFf, cfg.quant);
  const layerBytes = normBytes + layerMatBytes;
  const totalBytes = layersOffset + cfg.nLayers * layerBytes;
  return { headerBytes, embOffset, embBytes, headOffset, headBytes, layersOffset, layerBytes, totalBytes };
}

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

export const BPE_MAGIC = 0x31455042;  // "BPE1"
export const BPE2_MAGIC = 0x32455042; // "BPE2"

/** Lightweight 64-byte .sil header probe (probe_sil_header). */
export function probeSilHeader(buf: ArrayBuffer): SilConfig | null {
  if (buf.byteLength < 64) return null;
  const dv = new DataView(buf);
  const magic = dv.getUint32(0, true), version = dv.getUint32(4, true);
  if (magic !== SIL_MAGIC || version !== 1) return null;
  const i32 = (o: number): number => dv.getInt32(o, true);
  const nHeads = i32(20), nKvHeads = i32(24), headDim = i32(28);
  if (nKvHeads <= 0 || nHeads % nKvHeads !== 0) return null;
  return {
    magic, version,
    vocab: i32(8), dModel: i32(12), nLayers: i32(16), nHeads, nKvHeads,
    headDim, dFf: i32(32), maxSeq: i32(36),
    ropeTheta: dv.getFloat32(40, true), rmsEps: dv.getFloat32(44, true),
    quant: i32(48), tied: i32(52), subln: i32(56), flags: dv.getUint32(60, true),
    qDim: nHeads * headDim, kvDim: nKvHeads * headDim,
  };
}

/** Lightweight 12-byte .silbpe header probe (probe_bpe_header). */
export function probeBpeHeader(buf: ArrayBuffer): { vocab: number; version: 1 | 2 } | null {
  if (buf.byteLength < 12) return null;
  const dv = new DataView(buf);
  const magic = dv.getUint32(0, true);
  if (magic === BPE_MAGIC) {
    const vs = dv.getInt32(4, true);
    return vs > 0 ? { vocab: vs, version: 1 } : null;
  }
  if (magic === BPE2_MAGIC) {
    const vs = dv.getInt32(8, true);
    return vs > 0 ? { vocab: vs, version: 2 } : null;
  }
  return null;
}

function fp32ToFp16(val: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = x & 0x7fffff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | (mant >>> 13);
}

export interface SyntheticSilSpec {
  vocab: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  nKvHeads: number;
  headDim: number;
  dFf: number;
  maxSeq?: number;
  quant: number;
  subln?: number;
  flags?: number;
  seed?: number;
}

/**
 * Direct in-browser synthetic .sil generator matching sil_model_create_synthetic_direct() in silicon_format.c.
 * Used for zero-download Self-Test (`--self-test`) and Industry Shape Sweep (`--bench-shapes`).
 */
export function createSyntheticSil(spec: SyntheticSilSpec): ArrayBuffer {
  const maxSeq = spec.maxSeq ?? 64;
  const subln = spec.subln ?? 0;
  const flags = spec.flags ?? 0;
  const qt = spec.quant;
  const qDim = spec.nHeads * spec.headDim;
  const kvDim = spec.nKvHeads * spec.headDim;

  const matBytes = (rows: number, cols: number): { pcols: number; qb: number; sc: number; bytes: number } => {
    if (qt === QUANT.FP32) {
      const b = rows * cols * 4;
      return { pcols: cols, qb: b, sc: 0, bytes: b };
    }
    if (qt === QUANT.Q4_0) {
      const pcols = alignUp(cols, 32);
      const qb = alignUp(rows * (pcols / 2), 128);
      const sc = alignUp(rows * (pcols / 32), 64);
      return { pcols, qb, sc, bytes: qb + sc * 2 };
    }
    const pcols = Math.ceil(cols / 80) * 80;
    const qb = alignUp(rows * (pcols / 5), 128);
    const sc = alignUp(rows, 64);
    return { pcols, qb, sc, bytes: qb + sc * 2 };
  };

  let total = 64 + (spec.vocab * spec.dModel + spec.dModel) * 4 + matBytes(spec.vocab, spec.dModel).bytes;
  const perLayerNorm = (2 * spec.dModel + (subln ? qDim + spec.dFf : 0)) * 4;
  const perLayerMats =
    matBytes(qDim, spec.dModel).bytes +
    2 * matBytes(kvDim, spec.dModel).bytes +
    matBytes(spec.dModel, qDim).bytes +
    2 * matBytes(spec.dFf, spec.dModel).bytes +
    matBytes(spec.dModel, spec.dFf).bytes;
  total += spec.nLayers * (perLayerNorm + perLayerMats);

  const buf = new ArrayBuffer(total);
  const dv = new DataView(buf);
  dv.setUint32(0, SIL_MAGIC, true);
  dv.setUint32(4, 1, true);
  dv.setInt32(8, spec.vocab, true);
  dv.setInt32(12, spec.dModel, true);
  dv.setInt32(16, spec.nLayers, true);
  dv.setInt32(20, spec.nHeads, true);
  dv.setInt32(24, spec.nKvHeads, true);
  dv.setInt32(28, spec.headDim, true);
  dv.setInt32(32, spec.dFf, true);
  dv.setInt32(36, maxSeq, true);
  dv.setFloat32(40, 10000.0, true);
  dv.setFloat32(44, 1e-5, true);
  dv.setInt32(48, qt, true);
  dv.setInt32(52, 1, true);
  dv.setInt32(56, subln, true);
  dv.setUint32(60, flags, true);

  let rng = (spec.seed ?? 1337) >>> 0 || 1337;
  const nextU32 = (): number => {
    rng ^= rng << 13; rng >>>= 0;
    rng ^= rng >>> 17;
    rng ^= rng << 5; rng >>>= 0;
    return rng;
  };
  const nextSigned = (): number => ((nextU32() & 0xffff) / 32768.0) - 1.0;

  let cur = 64;
  const fillOnes = (n: number): void => {
    const a = new Float32Array(buf, cur, n);
    a.fill(1.0);
    cur += n * 4;
  };
  const fillRandF32 = (n: number, scale: number): void => {
    const a = new Float32Array(buf, cur, n);
    for (let i = 0; i < n; i++) a[i] = nextSigned() * scale;
    cur += n * 4;
  };
  const fillMat = (rows: number, cols: number, scale: number): void => {
    const info = matBytes(rows, cols);
    if (qt === QUANT.FP32) {
      fillRandF32(rows * cols, scale);
      return;
    }
    const qs = new Uint8Array(buf, cur, info.qb);
    cur += info.qb;
    const sc = new Uint16Array(buf, cur, info.sc);
    cur += info.sc * 2;
    const hScale = fp32ToFp16(scale);
    if (qt === QUANT.Q4_0) {
      const rowQb = info.pcols / 2, nb = info.pcols / 32;
      const dH = fp32ToFp16(scale / 7.0);
      for (let r = 0; r < rows; r++) {
        for (let b = 0; b < nb; b++) sc[r * nb + b] = dH;
        const base = r * rowQb;
        for (let c = 0; c < rowQb; c++) {
          const col0 = 2 * c, col1 = col0 + 1;
          const u0 = col0 < cols ? (nextU32() & 15) : 8;
          const u1 = col1 < cols ? (nextU32() & 15) : 8;
          qs[base + c] = u0 | (u1 << 4);
        }
      }
    } else {
      const ng = info.pcols / 5;
      for (let r = 0; r < rows; r++) {
        sc[r] = hScale;
        const base = r * ng;
        for (let g = 0; g < ng; g++) {
          const c0 = g * 5;
          if (c0 + 4 < cols) {
            qs[base + g] = nextU32() % 243;
          } else {
            let code = 0, p3 = 1;
            for (let k = 0; k < 5; k++) {
              const t = c0 + k < cols ? (nextU32() % 3) : 1;
              code += t * p3;
              p3 *= 3;
            }
            qs[base + g] = code;
          }
        }
      }
    }
  };

  fillRandF32(spec.vocab * spec.dModel, 0.04);
  fillOnes(spec.dModel);
  fillMat(spec.vocab, spec.dModel, 0.04);
  const sc = 1.0 / Math.sqrt(spec.dModel);
  const w2Sc = 0.5 / Math.sqrt(spec.dFf);
  for (let l = 0; l < spec.nLayers; l++) {
    fillOnes(spec.dModel);
    fillOnes(spec.dModel);
    if (subln) { fillOnes(qDim); fillOnes(spec.dFf); }
    fillMat(qDim, spec.dModel, sc);
    fillMat(kvDim, spec.dModel, sc);
    fillMat(kvDim, spec.dModel, sc);
    fillMat(spec.dModel, qDim, sc * 0.5);
    fillMat(spec.dFf, spec.dModel, sc);
    fillMat(spec.dFf, spec.dModel, sc);
    fillMat(spec.dModel, spec.dFf, w2Sc);
  }
  return buf;
}
