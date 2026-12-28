// .sil (SIL1) format entry module: compact FP16 TokenEmbedTable + re-exports from IO and synth helpers.
import { fp32ToFp16Bits, silLayout, type SilByteSource, type SilConfig } from './web_silicon_io.js';

export * from './web_silicon_io.js';
export * from './web_silicon_synth.js';

// ---- Fast IEEE-754 FP16 -> FP32 LUT & Compact Host TokenEmbedTable ----
let fp16ToFp32Lut: Float32Array | null = null;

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

export const COMPACT_EMB_THRESHOLD_BYTES = 512 * 1024 * 1024;

/**
 * Host embedding table supporting either direct FP32 (`<= 512 MiB`) or 2x-compressed IEEE-754 FP16 (`> 512 MiB`).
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

  /** Detach from any backing `.sil` ArrayBuffer, converting >512 MiB tables to compact FP16 automatically. */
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

  /** Stream `token_emb` from a `SilByteSource` in 16 MiB chunks directly into compact FP16 or FP32. */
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
