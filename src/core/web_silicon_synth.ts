// Direct in-browser synthetic .sil generator and >256 MiB procedural slice source.
import {
  QUANT, SIL_MAGIC, alignUp, fp32ToFp16Bits, silLayout, silMatrixBytes, silSourceFromBuffer,
  type SilByteSource, type SilConfig,
} from './web_silicon_io.js';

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
      if (offset === layout.headOffset && length === layout.headBytes) {
        const ab = new ArrayBuffer(length);
        new Float32Array(ab, 0, cfg.dModel).fill(1.0);
        const hm = fillSection(cfg.vocab, cfg.dModel, 0.04, (spec.seed ?? 1337) ^ 0x517cc1b7);
        new Uint8Array(ab, cfg.dModel * 4).set(hm);
        return ab;
      }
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
