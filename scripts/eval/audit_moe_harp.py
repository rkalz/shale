#!/usr/bin/env python3
"""HARP (arXiv:2612.46404) calibration-free MoE weight concentration analyzer.

Pure Python stdlib reader matching src/core/silicon_io.c (asserts EOF exactness).
Computes per-layer/per-expert channel importance scores, Gini concentration,
top-50% energy share, and compares HARP 3-tier hardware-aligned width allocation
against uniform intra-expert pruning under an exact global budget.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

SIL_MAGIC = 0x314C4953
SIL_QUANT_FP32 = 0
SIL_QUANT_Q4_0 = 1
SIL_QUANT_T158 = 2
SIL_QUANT_FP16 = 3
SIL_FLAG_ATTNRES = 1 << 4
SIL_FLAG_FP32_HEAD = 1 << 5
SIL_FLAG_FP16_HEAD = 1 << 6
SIL_FLAG_MOE = 1 << 7


def _build_t158_nnz_table() -> List[int]:
    tbl: List[int] = []
    for b in range(256):
        if b >= 243:
            tbl.append(0)
            continue
        v = b
        nnz = 0
        for _ in range(5):
            if (v % 3) != 1:
                nnz += 1
            v //= 3
        tbl.append(nnz)
    return tbl


_T158_NNZ = _build_t158_nnz_table()


def _read_f32(f: Any, n: int) -> array.array:
    raw = f.read(n * 4)
    if len(raw) != n * 4:
        raise EOFError(f"Expected {n * 4} FP32 bytes, got {len(raw)}")
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _read_u16(f: Any, n: int) -> array.array:
    raw = f.read(n * 2)
    if len(raw) != n * 2:
        raise EOFError(f"Expected {n * 2} U16 bytes, got {len(raw)}")
    arr = array.array("H")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _f16_to_f32(h: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0])


def _skip_matrix(f: Any, rows: int, cols: int, qtype: int) -> None:
    if qtype == SIL_QUANT_FP32:
        f.seek(rows * cols * 4, 1)
    elif qtype == SIL_QUANT_FP16:
        f.seek(rows * cols * 2, 1)
    elif qtype == SIL_QUANT_T158:
        pcols = ((cols + 79) // 80) * 80
        f.seek(rows * (pcols // 5) + rows * 2, 1)
    elif qtype == SIL_QUANT_Q4_0:
        pcols = ((cols + 31) // 32) * 32
        f.seek(rows * (pcols // 2) + rows * (pcols // 32) * 2, 1)
    else:
        raise ValueError(f"Unsupported quant_type={qtype}")


def _read_matrix_row_l2(f: Any, rows: int, cols: int, qtype: int) -> List[float]:
    if qtype == SIL_QUANT_FP32:
        data = _read_f32(f, rows * cols)
        out: List[float] = []
        for r in range(rows):
            off = r * cols
            ss = 0.0
            for c in range(cols):
                v = float(data[off + c])
                ss += v * v
            out.append(math.sqrt(ss))
        return out
    if qtype == SIL_QUANT_T158:
        pcols = ((cols + 79) // 80) * 80
        ng = pcols // 5
        qs = f.read(rows * ng)
        if len(qs) != rows * ng:
            raise EOFError(f"Short T158 qs: expected {rows * ng}, got {len(qs)}")
        scales = _read_u16(f, rows)
        nnz_tbl = _T158_NNZ
        out = []
        for r in range(rows):
            off = r * ng
            row_nnz = sum(nnz_tbl[b] for b in qs[off : off + ng])
            sc = abs(_f16_to_f32(int(scales[r])))
            out.append(sc * math.sqrt(float(row_nnz)))
        return out
    raise ValueError(f"Row L2 extraction supports FP32/T158, got quant_type={qtype}")


def gini_coeff(vals: List[float]) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    svals = sorted(max(0.0, float(v)) for v in vals)
    tot = sum(svals)
    if tot <= 1e-18:
        return 0.0
    num = 0.0
    for i, v in enumerate(svals, start=1):
        num += (2 * i - n - 1) * v
    return num / (float(n) * tot)


def top_frac_energy(vals: List[float], frac: float = 0.5) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    sq = sorted((float(v) * float(v) for v in vals), reverse=True)
    tot = sum(sq)
    if tot <= 1e-18:
        return 0.0
    k = max(1, min(n, int(round(n * frac))))
    return sum(sq[:k]) / tot


def analyze_sil_moe(path: Path) -> Tuple[Dict[str, Any], Dict[Tuple[int, int], List[float]]]:
    fsize = path.stat().st_size
    scores_by_le: Dict[Tuple[int, int], List[float]] = {}
    layers_meta: List[Dict[str, Any]] = []
    with path.open("rb") as f:
        hdr = f.read(64)
        if len(hdr) != 64:
            raise ValueError(f"Short header in {path}")
        (
            magic, ver, vocab, d_model, n_layers, n_heads, _nkv, head_dim,
            d_ff, _ms, _rt, _eps, qtype, tied, use_subln, arch_flags,
        ) = struct.unpack("<IIIIIIIIIIffIIII", hdr)
        if magic != SIL_MAGIC or ver != 1:
            raise ValueError(f"Invalid .sil header: magic={hex(magic)} ver={ver}")
        if not (arch_flags & SIL_FLAG_MOE):
            raise ValueError(f"Model is not MoE (arch_flags={hex(arch_flags)})")
        moe_raw = f.read(32)
        if len(moe_raw) != 32:
            raise ValueError("Short MoE header")
        n_exp, top_k, d_ff_exp, d_ff_shared, first_moe, _r0, _r1, _r2 = struct.unpack("<iiiiiiii", moe_raw)

        emb_n = vocab * d_model
        tied_f16 = bool(arch_flags & SIL_FLAG_FP16_HEAD) and bool(tied)
        tied_f32 = bool(arch_flags & SIL_FLAG_FP32_HEAD) and bool(tied) and not tied_f16
        f.seek(emb_n * (2 if tied_f16 else 4), 1)
        f.seek(d_model * 4, 1)  # rms_final
        if arch_flags & SIL_FLAG_ATTNRES:
            f.seek(d_model * 4, 1)  # attnres_final
        if not tied_f16 and not tied_f32:
            _skip_matrix(f, vocab, d_model, qtype)

        qdim = n_heads * head_dim
        kvdim = _nkv * head_dim
        for l in range(n_layers):
            is_moe = (l >= first_moe)
            sh_rows = d_ff_shared if is_moe else d_ff
            f.seek(d_model * 8, 1)  # rms_att, rms_ffn
            if use_subln:
                f.seek(qdim * 4, 1)
                if sh_rows > 0:
                    f.seek(sh_rows * 4, 1)
            if arch_flags & SIL_FLAG_ATTNRES:
                f.seek(d_model * 8, 1)  # attnres_att, attnres_ffn
            _skip_matrix(f, qdim, d_model, qtype)
            _skip_matrix(f, kvdim, d_model, qtype)
            _skip_matrix(f, kvdim, d_model, qtype)
            _skip_matrix(f, d_model, qdim, qtype)
            if sh_rows > 0:
                _skip_matrix(f, sh_rows, d_model, qtype)
                _skip_matrix(f, sh_rows, d_model, qtype)
                _skip_matrix(f, d_model, sh_rows, qtype)
            if is_moe:
                f.seek((n_exp * d_model + n_exp) * 4, 1)  # router_w, router_bias
                exp_rows: List[Dict[str, Any]] = []
                for e in range(n_exp):
                    n1 = _read_matrix_row_l2(f, d_ff_exp, d_model, qtype)
                    n3 = _read_matrix_row_l2(f, d_ff_exp, d_model, qtype)
                    _skip_matrix(f, d_model, d_ff_exp, qtype)
                    imp = [math.sqrt(a * b) for a, b in zip(n1, n3)]
                    scores_by_le[(l, e)] = imp
                    energy = sum(v * v for v in imp)
                    exp_rows.append({
                        "expert": e,
                        "energy": round(energy, 4),
                        "gini": round(gini_coeff(imp), 4),
                        "top50_energy": round(top_frac_energy(imp, 0.5), 4),
                        "mean_imp": round(sum(imp) / max(1, len(imp)), 5),
                    })
                l_tot = sum(er["energy"] for er in exp_rows) or 1.0
                for er in exp_rows:
                    er["layer_energy_share"] = round(er["energy"] / l_tot, 4)
                layers_meta.append({
                    "layer": l,
                    "layer_energy": round(l_tot, 4),
                    "mean_gini": round(sum(er["gini"] for er in exp_rows) / n_exp, 4),
                    "mean_top50_energy": round(sum(er["top50_energy"] for er in exp_rows) / n_exp, 4),
                    "experts": exp_rows,
                })
        end_pos = f.tell()
        if end_pos != fsize:
            raise AssertionError(f"EOF mismatch on {path}: parsed={end_pos} vs file_size={fsize}")

    info = {
        "model": str(path),
        "quant_type": int(qtype),
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "n_experts": int(n_exp),
        "top_k": int(top_k),
        "d_ff_expert": int(d_ff_exp),
        "d_ff_shared": int(d_ff_shared),
        "first_moe_layer": int(first_moe),
        "file_size_bytes": int(fsize),
        "moe_layers": layers_meta,
    }
    return info, scores_by_le


def allocate_harp_tiers(
    scores_by_le: Dict[Tuple[int, int], List[float]],
    d_ff: int,
    keep_ratio: float = 0.5,
    tiers: Tuple[int, int, int] | None = None,
) -> Dict[str, Any]:
    """Assign 3 hardware-aligned (multiple of 64) widths matching an exact global budget."""
    keys = sorted(scores_by_le.keys())
    n_pairs = len(keys)
    mid = max(64, (int(round(d_ff * keep_ratio)) // 64) * 64)
    if tiers is None:
        step = max(64, (mid // 2 // 64) * 64)
        lo = max(64, mid - step)
        hi = min(d_ff, mid + step)
        tiers = (lo, mid, hi)
    lo, mid, hi = tiers
    if not (0 < lo <= mid <= hi <= d_ff):
        raise ValueError(f"Invalid tiers={tiers} for d_ff={d_ff}")

    # Priority = expert total energy * (1 + gini) (calibration-free concentration weighting)
    ranked: List[Tuple[float, Tuple[int, int]]] = []
    tot_energy = 0.0
    unif_retained = 0.0
    for k in keys:
        vals = scores_by_le[k]
        e_tot = sum(v * v for v in vals)
        g = gini_coeff(vals)
        tot_energy += e_tot
        s_sq = sorted((v * v for v in vals), reverse=True)
        unif_retained += sum(s_sq[:mid])
        ranked.append((e_tot * (1.0 + g), k))
    ranked.sort(key=lambda t: t[0], reverse=True)

    # Exact symmetric 3-tier split: top third hi, middle third mid, bottom third lo (if hi-mid == mid-lo)
    widths: Dict[Tuple[int, int], int] = {k: mid for k in keys}
    target_total = mid * n_pairs
    n_swap = n_pairs // 3
    if (hi - mid) == (mid - lo) and n_swap > 0:
        for i in range(n_swap):
            widths[ranked[i][1]] = hi
            widths[ranked[n_pairs - 1 - i][1]] = lo
    else:
        # Greedy upgrade/downgrade preserving target_total
        cur = target_total
        for _, k in ranked:
            if cur + (hi - mid) <= target_total:
                widths[k] = hi
                cur += (hi - mid)
        for _, k in reversed(ranked):
            if cur - (mid - lo) >= target_total:
                widths[k] = lo
                cur -= (mid - lo)

    assert sum(widths.values()) == target_total, "HARP budget conservation failed"
    harp_retained = 0.0
    tier_counts = {str(lo): 0, str(mid): 0, str(hi): 0}
    for k in keys:
        w = widths[k]
        tier_counts[str(w)] = tier_counts.get(str(w), 0) + 1
        s_sq = sorted((v * v for v in scores_by_le[k]), reverse=True)
        harp_retained += sum(s_sq[:w])

    return {
        "tiers": [lo, mid, hi],
        "n_experts_total": n_pairs,
        "budget_total_channels": target_total,
        "tier_counts": tier_counts,
        "total_energy": round(tot_energy, 4),
        "uniform_retained_frac": round(unif_retained / max(1e-18, tot_energy), 5),
        "harp_retained_frac": round(harp_retained / max(1e-18, tot_energy), 5),
        "energy_gain_pts": round(100.0 * (harp_retained - unif_retained) / max(1e-18, tot_energy), 4),
        "widths": {f"L{k[0]}E{k[1]}": widths[k] for k in keys},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="HARP calibration-free MoE concentration analyzer")
    ap.add_argument("--model", required=True)
    ap.add_argument("--keep-ratio", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    info, scores_by_le = analyze_sil_moe(Path(args.model))
    harp = allocate_harp_tiers(scores_by_le, info["d_ff_expert"], keep_ratio=args.keep_ratio)
    result = {"summary": {k: v for k, v in info.items() if k != "moe_layers"}, "harp_alloc": {k: v for k, v in harp.items() if k != "widths"}, "moe_layers": info["moe_layers"], "harp_widths": harp["widths"]}

    all_ginis = [e["gini"] for lm in info["moe_layers"] for e in lm["experts"]]
    all_t50 = [e["top50_energy"] for lm in info["moe_layers"] for e in lm["experts"]]
    print(f"[HARP] {Path(args.model).name} | MoE layers={len(info['moe_layers'])} E={info['n_experts']} d_ff_exp={info['d_ff_expert']} EOF=EXACT")
    print(f"  gini: min={min(all_ginis):.4f} mean={sum(all_ginis)/len(all_ginis):.4f} max={max(all_ginis):.4f}")
    print(f"  top50_energy: min={min(all_t50):.4f} mean={sum(all_t50)/len(all_t50):.4f} max={max(all_t50):.4f}")
    print(f"  3-tier {harp['tiers']} counts={harp['tier_counts']} | uniform={100*harp['uniform_retained_frac']:.3f}% vs HARP={100*harp['harp_retained_frac']:.3f}% (+{harp['energy_gain_pts']:.3f} pts)")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
