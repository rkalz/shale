// .sil (SIL1) parser, deterministic slice layout, range-streamed `SilByteSource`, and compact FP16 `TokenEmbedTable`.
// Zero-copy for in-memory ArrayBuffers; zero-multi-GB-allocation layer-by-layer streaming for 1.7B–3B+ models.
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
  // Server returned 200 OK (no Range support): consume body once
  const full = await probe.arrayBuffer();
  opts.onReadBytes?.(full.byteLength, full.byteLength);
  return silSourceFromBuffer(full);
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

// ---- Fast IEEE-754 FP16 <-> FP32 LUT & Compact Host TokenEmbedTable ----
let fp16ToFp32Lut: Float32Array | null = null;
const f32Conv = new Float32Array(1);
const u32Conv = new Uint32Array(f32Conv.buffer);

function ensureFp16Lut(): Float32Array {
  if (fp16ToFp32Lut) return fp16ToFp32Lut;
  const lut = new Float32Array(65536);
  const tmpU = new Uint32Array(1);
  const tmpF = new Float32Array(tmpU.buffer);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    let exp = (h >>> 10) & 0x1f;
    let mant = h & 0x03ff;
    let bits: number;
    if (exp === 0) {
      if (mant === 0) {
        bits = sign;
      } else {
        exp = 1;
        while ((mant & 0x0400) === 0) { mant <<= 1; exp--; }
        mant &= 0x03ff;
        bits = sign | ((exp + 112) << 23) | (mant << 13);
      }
    } else if (exp === 31) {
      bits = sign | 0x7f800000 | (mant << 13);
    } else {
      bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    tmpU[0] = bits >>> 0;
    lut[h] = tmpF[0];
  }
  fp16ToFp32Lut = lut;
  return lut;
}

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

export const COMPACT_EMB_THRESHOLD_BYTES = 512 * 1024 * 1024;

/**
 * Host embedding table supporting either direct FP32 (`<= 64 MiB`) or 2x-compressed IEEE-754 FP16 (`> 64 MiB`,
 * saving 125 MiB on TinyLlama-1.1B, 192 MiB on SmolLM2-1.7B, and 751.5 MiB on Llama-3.2-3B).
 */
export class TokenEmbedTable {
  readonly vocab: number;
  readonly dModel: number;
  f32: Float32Array | null;
  f16: Uint16Array | null;
  private rowScratch: Float32Array;

  constructor(vocab: number, dModel: number, data: Float32Array | Uint16Array) {
    this.vocab = vocab;
    this.dModel = dModel;
    if (data instanceof Float32Array) {
      this.f32 = data;
      this.f16 = null;
    } else {
      this.f32 = null;
      this.f16 = data;
      ensureFp16Lut();
    }
    this.rowScratch = new Float32Array(dModel);
  }

  get byteLength(): number {
    return this.f32 ? this.f32.byteLength : (this.f16?.byteLength ?? 0);
  }

  get isFp16(): boolean {
    return this.f16 !== null;
  }

  /** Return a `dModel`-float view for `token` (zero-copy subarray for FP32, <1 µs LUT unpack into scratch or `dst` for FP16). */
  row(token: number, dst?: Float32Array): Float32Array {
    const t = (token >= 0 && token < this.vocab) ? token : 0;
    const base = t * this.dModel;
    if (this.f32) {
      const sub = this.f32.subarray(base, base + this.dModel);
      if (dst) { dst.set(sub); return dst; }
      return sub;
    }
    const lut = ensureFp16Lut();
    const src = this.f16!;
    const out = dst ?? this.rowScratch;
    for (let i = 0; i < this.dModel; i++) out[i] = lut[src[base + i]];
    return out;
  }

  /** Detach from any backing `.sil` ArrayBuffer, converting >64 MiB tables to compact FP16 automatically. */
  detach(forceFp16?: boolean): TokenEmbedTable {
    if (this.f16) {
      if (this.f16.byteOffset !== 0 || this.f16.buffer.byteLength !== this.f16.byteLength) {
        this.f16 = this.f16.slice();
      }
      return this;
    }
    const src = this.f32!;
    const useFp16 = forceFp16 ?? (src.byteLength > COMPACT_EMB_THRESHOLD_BYTES);
    if (useFp16) {
      const dst = new Uint16Array(src.length);
      for (let i = 0; i < src.length; i++) dst[i] = fp32ToFp16Bits(src[i]);
      this.f16 = dst;
      this.f32 = null;
      ensureFp16Lut();
      return this;
    }
    if (src.byteOffset !== 0 || src.buffer.byteLength !== src.byteLength) {
      this.f32 = src.slice();
    }
    return this;
  }

  /** Export packed FP16 `Uint16Array` for GPU `EMBED_STEP` upload (2x smaller VRAM footprint for `forwardBurst`). */
  toFp16Array(): Uint16Array {
    if (this.f16) return this.f16;
    const src = this.f32!;
    const dst = new Uint16Array(src.length);
    for (let i = 0; i < src.length; i++) dst[i] = fp32ToFp16Bits(src[i]);
    return dst;
  }

  /** Stream `token_emb` from a `SilByteSource` in 16 MiB chunks directly into compact FP16 (`> 64 MiB`) or FP32 (`<= 64 MiB`). */
  static async fromSource(src: SilByteSource, cfg: SilConfig): Promise<TokenEmbedTable> {
    const layout = silLayout(cfg);
    const totalFloats = cfg.vocab * cfg.dModel;
    if (layout.embBytes <= COMPACT_EMB_THRESHOLD_BYTES) {
      const ab = await src.sliceBytes(layout.embOffset, layout.embBytes);
      return new TokenEmbedTable(cfg.vocab, cfg.dModel, new Float32Array(ab));
    }
    const dst = new Uint16Array(totalFloats);
    const CHUNK_FLOATS = 4 * 1024 * 1024; // 16 MiB FP32 scratch per chunk
    let doneFloats = 0;
    while (doneFloats < totalFloats) {
      const nF = Math.min(CHUNK_FLOATS, totalFloats - doneFloats);
      const ab = await src.sliceBytes(layout.embOffset + doneFloats * 4, nF * 4);
      const chunk = new Float32Array(ab);
      for (let i = 0; i < nF; i++) dst[doneFloats + i] = fp32ToFp16Bits(chunk[i]);
      doneFloats += nF;
    }
    return new TokenEmbedTable(cfg.vocab, cfg.dModel, dst);
  }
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
    const hScale = fp32ToFp16Bits(scale);
    if (qt === QUANT.Q4_0) {
      const rowQb = info.pcols / 2, nb = info.pcols / 32;
      const dH = fp32ToFp16Bits(scale / 7.0);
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

/** Also create a `SilByteSource` for a synthetic `.sil` of arbitrary (>2 GiB) size on the fly without allocating a giant buffer! */
export function createSyntheticSilSource(spec: SyntheticSilSpec): SilByteSource {
  const maxSeq = spec.maxSeq ?? 64;
  const subln = spec.subln ?? 0;
  const flags = spec.flags ?? 0;
  const qt = spec.quant;
  const cfg: SilConfig = {
    magic: SIL_MAGIC, version: 1,
    vocab: spec.vocab, dModel: spec.dModel, nLayers: spec.nLayers,
    nHeads: spec.nHeads, nKvHeads: spec.nKvHeads, headDim: spec.headDim,
    dFf: spec.dFf, maxSeq, ropeTheta: 10000.0, rmsEps: 1e-5,
    quant: qt, tied: 1, subln, flags,
    qDim: spec.nHeads * spec.headDim, kvDim: spec.nKvHeads * spec.headDim,
  };
  const layout = silLayout(cfg);
  if (layout.totalBytes <= 256 * 1024 * 1024) {
    return silSourceFromBuffer(createSyntheticSil(spec));
  }
  // Procedural deterministic slice generator for >256 MiB / >2 GiB synthetic shapes (e.g. Llama-3.2-3B, Mistral-7B)
  const hdr = new ArrayBuffer(64);
  const dv = new DataView(hdr);
  dv.setUint32(0, SIL_MAGIC, true); dv.setUint32(4, 1, true);
  dv.setInt32(8, cfg.vocab, true); dv.setInt32(12, cfg.dModel, true);
  dv.setInt32(16, cfg.nLayers, true); dv.setInt32(20, cfg.nHeads, true);
  dv.setInt32(24, cfg.nKvHeads, true); dv.setInt32(28, cfg.headDim, true);
  dv.setInt32(32, cfg.dFf, true); dv.setInt32(36, cfg.maxSeq, true);
  dv.setFloat32(40, cfg.ropeTheta, true); dv.setFloat32(44, cfg.rmsEps, true);
  dv.setInt32(48, qt, true); dv.setInt32(52, 1, true);
  dv.setInt32(56, subln, true); dv.setUint32(60, flags, true);

  const fillSection = (rows: number, cols: number, scale: number, seed: number): Uint8Array => {
    const bytes = silMatrixBytes(rows, cols, qt);
    const ab = new ArrayBuffer(bytes);
    let rng = seed >>> 0 || 1337;
    const nextU32 = (): number => { rng ^= rng << 13; rng >>>= 0; rng ^= rng >>> 17; rng ^= rng << 5; rng >>>= 0; return rng; };
    if (qt === QUANT.FP32) {
      const f = new Float32Array(ab);
      for (let i = 0; i < f.length; i++) f[i] = (((nextU32() & 0xffff) / 32768.0) - 1.0) * scale;
    } else if (qt === QUANT.Q4_0) {
      const pcols = alignUp(cols, 32);
      const qb = alignUp(rows * (pcols / 2), 128);
      const scLen = alignUp(rows * (pcols / 32), 64);
      const qs = new Uint8Array(ab, 0, qb);
      const sc = new Uint16Array(ab, qb, scLen);
      sc.fill(fp32ToFp16Bits(scale / 7.0));
      const u32 = new Uint32Array(ab, 0, qb >>> 2);
      for (let i = 0; i < u32.length; i++) u32[i] = nextU32();
      if (cols < pcols) {
        const rowQb = pcols / 2;
        for (let r = 0; r < rows; r++) {
          for (let c = Math.floor(cols / 2); c < rowQb; c++) {
            const c0 = 2 * c;
            const n0 = c0 < cols ? (qs[r * rowQb + c] & 15) : 8;
            qs[r * rowQb + c] = n0 | (8 << 4);
          }
        }
      }
    } else {
      const pcols = Math.ceil(cols / 80) * 80;
      const qb = alignUp(rows * (pcols / 5), 128);
      const scLen = alignUp(rows, 64);
      const qs = new Uint8Array(ab, 0, qb);
      const sc = new Uint16Array(ab, qb, scLen);
      sc.fill(fp32ToFp16Bits(scale));
      const ng = pcols / 5;
      for (let r = 0; r < rows; r++) {
        const base = r * ng;
        for (let g = 0; g < ng; g++) {
          const c0 = g * 5;
          if (c0 + 4 < cols) qs[base + g] = nextU32() % 243;
          else {
            let code = 0, p3 = 1;
            for (let k = 0; k < 5; k++) { code += (c0 + k < cols ? (nextU32() % 3) : 1) * p3; p3 *= 3; }
            qs[base + g] = code;
          }
        }
      }
    }
    return new Uint8Array(ab);
  };

  return {
    byteLength: layout.totalBytes,
    async sliceBytes(offset: number, length: number): Promise<ArrayBuffer> {
      if (offset === 0 && length === 64) return hdr.slice(0);
      // Embedding chunks
      if (offset >= layout.embOffset && offset + length <= layout.headOffset) {
        const ab = new ArrayBuffer(length);
        const f = new Float32Array(ab);
        let rng = ((spec.seed ?? 1337) ^ ((offset >>> 2) * 0x9e3779b9)) >>> 0 || 1;
        for (let i = 0; i < f.length; i++) {
          rng ^= rng << 13; rng >>>= 0; rng ^= rng >>> 17; rng ^= rng << 5; rng >>>= 0;
          f[i] = (((rng & 0xffff) / 32768.0) - 1.0) * 0.04;
        }
        return ab;
      }
      // Head slice
      if (offset === layout.headOffset && length === layout.headBytes) {
        const ab = new ArrayBuffer(length);
        new Float32Array(ab, 0, cfg.dModel).fill(1.0);
        const hm = fillSection(cfg.vocab, cfg.dModel, 0.04, (spec.seed ?? 1337) ^ 0x517cc1b7);
        new Uint8Array(ab, cfg.dModel * 4).set(hm);
        return ab;
      }
      // Single layer slice (or contiguous range of layers)
      if (offset >= layout.layersOffset && (offset - layout.layersOffset) % layout.layerBytes === 0 && length % layout.layerBytes === 0) {
        const l0 = (offset - layout.layersOffset) / layout.layerBytes;
        const nL = length / layout.layerBytes;
        const ab = new ArrayBuffer(length);
        const dst = new Uint8Array(ab);
        const sc = 1.0 / Math.sqrt(cfg.dModel), w2Sc = 0.5 / Math.sqrt(cfg.dFf);
        let wOff = 0;
        for (let l = l0; l < l0 + nL; l++) {
          const seedBase = ((spec.seed ?? 1337) ^ ((l + 1) * 0x9e3779b9)) >>> 0 || 1;
          const normFloats = 2 * cfg.dModel + (subln ? cfg.qDim + cfg.dFf : 0);
          new Float32Array(ab, wOff, normFloats).fill(1.0);
          wOff += normFloats * 4;
          const mats: [number, number, number, number][] = [
            [cfg.qDim, cfg.dModel, sc, 1], [cfg.kvDim, cfg.dModel, sc, 2], [cfg.kvDim, cfg.dModel, sc, 3],
            [cfg.dModel, cfg.qDim, sc * 0.5, 4], [cfg.dFf, cfg.dModel, sc, 5], [cfg.dFf, cfg.dModel, sc, 6],
            [cfg.dModel, cfg.dFf, w2Sc, 7],
          ];
          for (const [r, c, s, tag] of mats) {
            const bytes = fillSection(r, c, s, seedBase ^ (tag * 0x85ebca6b));
            dst.set(bytes, wOff);
            wOff += bytes.byteLength;
          }
        }
        return ab;
      }
      // General cross-section slice assembler (supports arbitrary chunked streaming consumers)
      const s0 = Math.max(0, Math.min(layout.totalBytes, offset));
      const s1 = Math.max(s0, Math.min(layout.totalBytes, offset + length));
      const out = new Uint8Array(s1 - s0);
      const copyOverlap = (secStart: number, secLen: number, gen: () => ArrayBuffer): void => {
        const lo = Math.max(s0, secStart);
        const hi = Math.min(s1, secStart + secLen);
        if (hi <= lo) return;
        const buf = new Uint8Array(gen());
        out.set(buf.subarray(lo - secStart, hi - secStart), lo - s0);
      };
      copyOverlap(0, 64, () => hdr);
      if (s0 < layout.headOffset && s1 > layout.embOffset) {
        const eLo = Math.floor((Math.max(s0, layout.embOffset) - layout.embOffset) / 4) * 4 + layout.embOffset;
        const eHi = Math.min(layout.headOffset, Math.ceil((Math.min(s1, layout.headOffset) - layout.embOffset) / 4) * 4 + layout.embOffset);
        if (eHi > eLo) {
          const eAb = await this.sliceBytes(eLo, eHi - eLo);
          const lo = Math.max(s0, eLo), hi = Math.min(s1, eHi);
          out.set(new Uint8Array(eAb, lo - eLo, hi - lo), lo - s0);
        }
      }
      if (s0 < layout.layersOffset && s1 > layout.headOffset) {
        const hAb = await this.sliceBytes(layout.headOffset, layout.headBytes);
        const lo = Math.max(s0, layout.headOffset), hi = Math.min(s1, layout.layersOffset);
        out.set(new Uint8Array(hAb, lo - layout.headOffset, hi - lo), lo - s0);
      }
      if (s1 > layout.layersOffset) {
        const firstL = Math.max(0, Math.floor((Math.max(s0, layout.layersOffset) - layout.layersOffset) / layout.layerBytes));
        const lastL = Math.min(cfg.nLayers - 1, Math.floor((s1 - 1 - layout.layersOffset) / layout.layerBytes));
        for (let l = firstL; l <= lastL; l++) {
          const lOff = layout.layersOffset + l * layout.layerBytes;
          const lAb = await this.sliceBytes(lOff, layout.layerBytes);
          const lo = Math.max(s0, lOff), hi = Math.min(s1, lOff + layout.layerBytes);
          out.set(new Uint8Array(lAb, lo - lOff, hi - lo), lo - s0);
        }
      }
      return out.buffer;
    },
  };
}
