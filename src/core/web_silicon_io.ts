// .sil (SIL1) header types, byte sources, deterministic slice layout, parsers, and FP16 conversion helper.
// Layout reference: docs/SIL-FORMAT.md, src/core/silicon_format.c.

export const QUANT = { FP32: 0, Q4_0: 1, T158: 2 } as const;
export const FLAG = { QKNORM: 1 << 0, VRES: 1 << 1, SOFTCAP: 1 << 2, SILU: 1 << 3 } as const;
export const SIL_MAGIC = 0x314c4953;
export const QUANT_NAMES = ['FP32', 'Q4_0', 'T158'];
export const BPE_MAGIC = 0x31455042;  // "BPE1"
export const BPE2_MAGIC = 0x32455042; // "BPE2"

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

/** Range-readable `.sil` byte source enabling layer-by-layer streaming of 1.5B–7B+ models (> 2 GiB) without a single giant ArrayBuffer. */
export interface SilByteSource {
  readonly byteLength: number;
  sliceBytes(offset: number, length: number): Promise<ArrayBuffer>;
}

export type SilInput = ArrayBuffer | SilByteSource;

export function isSilByteSource(x: unknown): x is SilByteSource {
  return typeof x === 'object' && x !== null && 'sliceBytes' in x && typeof (x as SilByteSource).sliceBytes === 'function';
}

export function silSourceFromBuffer(buf: ArrayBuffer): SilByteSource {
  return {
    byteLength: buf.byteLength,
    async sliceBytes(offset: number, length: number): Promise<ArrayBuffer> {
      const s = Math.max(0, Math.min(buf.byteLength, offset));
      const e = Math.max(s, Math.min(buf.byteLength, offset + length));
      return buf.slice(s, e);
    },
  };
}

export function silSourceFromBlob(blob: Blob, onReadBytes?: (bytes: number) => void): SilByteSource {
  return {
    byteLength: blob.size,
    async sliceBytes(offset: number, length: number): Promise<ArrayBuffer> {
      const s = Math.max(0, Math.min(blob.size, offset));
      const e = Math.max(s, Math.min(blob.size, offset + length));
      const ab = await blob.slice(s, e).arrayBuffer();
      onReadBytes?.(ab.byteLength);
      return ab;
    },
  };
}

/**
 * Create an HTTP Range-backed `SilByteSource` when the server supports `206 Partial Content` (enabling >2 GiB
 * models over HTTP without allocating a full-file ArrayBuffer), falling back to a single fetch when `200 OK` is returned.
 */
export async function silSourceFromUrl(
  url: string,
  opts: { expectedBytes?: number; onReadBytes?: (doneDelta: number, total: number) => void } = {},
): Promise<SilByteSource> {
  const probe = await fetch(url, { headers: { Range: 'bytes=0-63' }, cache: 'no-store' });
  if (!probe.ok) throw new Error(`HTTP ${probe.status} (${probe.statusText}) fetching ${url}`);
  if (probe.status === 206) {
    const cr = probe.headers.get('Content-Range') ?? '';
    const m = /\/(\d+)\s*$/.exec(cr);
    const total = m ? Number(m[1]) : (opts.expectedBytes ?? 0);
    const hdr64 = await probe.arrayBuffer();
    opts.onReadBytes?.(hdr64.byteLength, total);
    if (total > 0) {
      return {
        byteLength: total,
        async sliceBytes(offset: number, length: number): Promise<ArrayBuffer> {
          if (length <= 0 || offset >= total) return new ArrayBuffer(0);
          if (offset === 0 && length <= hdr64.byteLength) return hdr64.slice(0, length);
          const end = Math.min(total - 1, offset + length - 1);
          const r = await fetch(url, { headers: { Range: `bytes=${offset}-${end}` } });
          if (!r.ok) throw new Error(`HTTP ${r.status} reading range ${offset}-${end} of ${url}`);
          const ab = await r.arrayBuffer();
          opts.onReadBytes?.(ab.byteLength, total);
          return r.status === 206 ? ab : ab.slice(offset, offset + length);
        },
      };
    }
  }
  const full = await probe.arrayBuffer();
  opts.onReadBytes?.(full.byteLength, full.byteLength);
  return silSourceFromBuffer(full);
}

export const alignUp = (v: number, a: number): number => Math.ceil(v / a) * a;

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

/** Exact byte size of a serialized matrix in SIL1 format (matches `take_mat` in `wasm_mem.c`). */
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

/** Exact bytes of weights streamed per generated token computed solely from `SilConfig` (works without loading full buffer). */
export function activeBytesFromConfig(cfg: SilConfig): number {
  const qDim = cfg.nHeads * cfg.headDim;
  const kvDim = cfg.nKvHeads * cfg.headDim;
  const matActive = (rows: number, cols: number): number => {
    if (cfg.quant === QUANT.FP32) return rows * cols * 4;
    if (cfg.quant === QUANT.Q4_0) {
      const pcols = alignUp(cols, 32);
      return alignUp(rows * (pcols / 2), 128) + alignUp(rows * (pcols / 32), 64) * 2;
    }
    const pcols = Math.ceil(cols / 80) * 80;
    return alignUp(rows * (pcols / 5), 128) + alignUp(rows, 64) * 2;
  };
  const head = cfg.dModel * 4 + matActive(cfg.vocab, cfg.dModel);
  const perLayerNorm = (2 * cfg.dModel + (cfg.subln ? qDim + cfg.dFf : 0)) * 4;
  const perLayerMat =
    matActive(qDim, cfg.dModel) +
    2 * matActive(kvDim, cfg.dModel) +
    matActive(cfg.dModel, qDim) +
    2 * matActive(cfg.dFf, cfg.dModel) +
    matActive(cfg.dModel, cfg.dFf);
  return cfg.dModel * 4 + head + cfg.nLayers * (perLayerNorm + perLayerMat);
}

function makeSliceReader(buffer: ArrayBuffer, startOffset = 0, quant: number) {
  let cur = startOffset;
  const f32 = (n: number): Float32Array => {
    if (cur + n * 4 > buffer.byteLength) throw new Error('sil: truncated');
    const a = new Float32Array(buffer, cur, n);
    cur += n * 4;
    return a;
  };
  const mat = (rows: number, cols: number): SilMatrix => {
    const m: SilMatrix = { rows, cols, qt: quant, pcols: cols, f32: null, qs: null, sc: null };
    if (quant === QUANT.FP32) { m.f32 = f32(rows * cols); return m; }
    let qb: number, sc: number;
    if (quant === QUANT.Q4_0) {
      m.pcols = alignUp(cols, 32);
      qb = alignUp(rows * (m.pcols / 2), 128);
      sc = alignUp(rows * (m.pcols / 32), 64);
    } else if (quant === QUANT.T158) {
      m.pcols = Math.ceil(cols / 80) * 80;
      qb = alignUp(rows * (m.pcols / 5), 128);
      sc = alignUp(rows, 64);
    } else {
      throw new Error('sil: unknown quant ' + quant);
    }
    if (cur + qb + sc * 2 > buffer.byteLength) throw new Error('sil: truncated');
    m.qs = new Uint8Array(buffer, cur, qb); cur += qb;
    m.sc = new Uint16Array(buffer, cur, sc); cur += sc * 2;
    return m;
  };
  return { f32, mat };
}

/** Parse only `rmsFinal` + `head` from a `[headOffset, headOffset + headBytes)` `.sil` slice. */
export function parseSilHeadSlice(sliceBuf: ArrayBuffer, cfg: SilConfig): { rmsFinal: Float32Array; head: SilMatrix } {
  const rd = makeSliceReader(sliceBuf, 0, cfg.quant);
  const rmsFinal = rd.f32(cfg.dModel);
  const head = rd.mat(cfg.vocab, cfg.dModel);
  return { rmsFinal, head };
}

/** Parse a single transformer layer from a `[layersOffset + l * layerBytes, + layerBytes)` `.sil` slice. */
export function parseSilLayerSlice(sliceBuf: ArrayBuffer, cfg: SilConfig): SilLayer {
  const rd = makeSliceReader(sliceBuf, 0, cfg.quant);
  const rmsAtt = rd.f32(cfg.dModel), rmsFfn = rd.f32(cfg.dModel);
  let rmsSubAtt: Float32Array | undefined, rmsSubFfn: Float32Array | undefined;
  if (cfg.subln) { rmsSubAtt = rd.f32(cfg.qDim); rmsSubFfn = rd.f32(cfg.dFf); }
  const wq = rd.mat(cfg.qDim, cfg.dModel), wk = rd.mat(cfg.kvDim, cfg.dModel), wv = rd.mat(cfg.kvDim, cfg.dModel);
  const wo = rd.mat(cfg.dModel, cfg.qDim);
  const w1 = rd.mat(cfg.dFf, cfg.dModel), w3 = rd.mat(cfg.dFf, cfg.dModel), w2 = rd.mat(cfg.dModel, cfg.dFf);
  return { rmsAtt, rmsFfn, rmsSubAtt, rmsSubFfn, wq, wk, wv, wo, w1, w3, w2 };
}

export function parseSil(input: ArrayBuffer | ArrayBufferView): SilModel {
  const buffer: ArrayBuffer = input instanceof ArrayBuffer
    ? input
    : (input.buffer.slice(input.byteOffset, input.byteOffset + input.byteLength) as ArrayBuffer);
  const cfg = probeSilHeader(buffer);
  if (!cfg) {
    if (buffer.byteLength < 64) throw new Error('sil: file too small');
    const dv = new DataView(buffer);
    if (dv.getUint32(0, true) !== SIL_MAGIC || dv.getUint32(4, true) !== 1) throw new Error('sil: bad magic/version');
    throw new Error('sil: bad head config');
  }
  const rd = makeSliceReader(buffer, 64, cfg.quant);
  const tokEmb = rd.f32(cfg.vocab * cfg.dModel);
  const rmsFinal = rd.f32(cfg.dModel);
  const head = rd.mat(cfg.vocab, cfg.dModel);
  const layers: SilLayer[] = [];
  for (let l = 0; l < cfg.nLayers; l++) {
    const rmsAtt = rd.f32(cfg.dModel), rmsFfn = rd.f32(cfg.dModel);
    let rmsSubAtt: Float32Array | undefined, rmsSubFfn: Float32Array | undefined;
    if (cfg.subln) { rmsSubAtt = rd.f32(cfg.qDim); rmsSubFfn = rd.f32(cfg.dFf); }
    const wq = rd.mat(cfg.qDim, cfg.dModel), wk = rd.mat(cfg.kvDim, cfg.dModel), wv = rd.mat(cfg.kvDim, cfg.dModel);
    const wo = rd.mat(cfg.dModel, cfg.qDim);
    const w1 = rd.mat(cfg.dFf, cfg.dModel), w3 = rd.mat(cfg.dFf, cfg.dModel), w2 = rd.mat(cfg.dModel, cfg.dFf);
    layers.push({ rmsAtt, rmsFfn, rmsSubAtt, rmsSubFfn, wq, wk, wv, wo, w1, w3, w2 });
  }
  return { cfg, buffer, tokEmb, rmsFinal, head, layers };
}

/** Probe `SilConfig` from either an `ArrayBuffer` or a `SilByteSource` (reads only 64 bytes). */
export async function readSilConfig(input: SilInput): Promise<SilConfig> {
  const hdrBuf = isSilByteSource(input) ? await input.sliceBytes(0, 64) : input;
  const cfg = probeSilHeader(hdrBuf);
  if (!cfg) throw new Error('sil: invalid or truncated 64-byte SIL1 header');
  return cfg;
}

const f32Conv = new Float32Array(1);
const u32Conv = new Uint32Array(f32Conv.buffer);

export function fp32ToFp16Bits(val: number): number {
  f32Conv[0] = val;
  const x = u32Conv[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | ((mant + 0x1000) >>> 13);
  }
  if (exp === 0xff - 127 + 15) {
    return mant === 0 ? (sign | 0x7c00) : (sign | 0x7c00 | (mant >>> 13) | 1);
  }
  const rounded = sign | (exp << 10) | ((mant + 0x1000) >>> 13);
  return exp > 30 || ((rounded & 0x7c00) === 0x7c00 && exp <= 30) ? (sign | 0x7bff) : rounded;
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
