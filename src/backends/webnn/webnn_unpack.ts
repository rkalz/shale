// FP16/FP32 weight unpacking helpers and options type for the WebNN inference engine.
import { QUANT, type SilMatrix } from '../../core/web_silicon_format.js';
import type { MLDeviceType } from './webnn_device.js';

export interface WebNnOptions {
  /** Target WebNN device label ('cpu' | 'gpu' | 'npu', default 'npu'). */
  deviceType?: MLDeviceType;
  /** Force weight GEMM precision ('auto' uses FP32 for QUANT.FP32 and FP16 ANE/GPU/AMX GEMM for Q4_0/T158). */
  precision?: 'auto' | 'fp16' | 'fp32';
  /** Copy `token_emb` into a standalone Float32Array so the full `.sil` ArrayBuffer can be GC'd. */
  detachHostBuffer?: boolean;
}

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

export function unpackMatrixFp16(m: SilMatrix): Uint16Array {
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

export function unpackMatrixFp32(m: SilMatrix): Float32Array {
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
