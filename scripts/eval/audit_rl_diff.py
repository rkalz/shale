#!/usr/bin/env python3
"""Audit pre- vs post-RL FP32 .sil checkpoints via tied embedding weight residuals.

Inspired by "RL Can Be Unscrambled: LLM Checkpoints Show What Was Really Rewarded"
(arXiv:2612.45376). Pure Python stdlib (zero numpy/torch deps); works on Shale's
Hybrid NorMuon runs where tok_emb/lm_head are updated by AdamW.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

SIL_MAGIC = 0x314C4953
SIL_FLAG_MOE = 1 << 7
SIL_QUANT_FP32 = 0
BPE1_MAGIC = 0x31455042
BPE2_MAGIC = 0x32455042


def load_sil_token_emb(path: Path) -> Tuple[Dict[str, int], array.array]:
    with path.open("rb") as f:
        hdr = f.read(64)
        if len(hdr) != 64:
            raise ValueError(f"Short header in {path}")
        (
            magic, ver, vocab, d_model, n_layers, _nh, _nkv, _hd,
            _dff, _ms, _rt, _eps, quant_type, tied, _subln, arch_flags,
        ) = struct.unpack("<IIIIIIIIIIffIIII", hdr)
        if magic != SIL_MAGIC or ver != 1:
            raise ValueError(f"Invalid .sil header in {path}: magic={hex(magic)} ver={ver}")
        if quant_type != SIL_QUANT_FP32:
            raise ValueError(f"Expected FP32 checkpoint for diff audit, got quant_type={quant_type}")
        if arch_flags & SIL_FLAG_MOE:
            if len(f.read(32)) != 32:
                raise ValueError(f"Short MoE header in {path}")
        count = vocab * d_model
        raw = f.read(count * 4)
        if len(raw) != count * 4:
            raise ValueError(f"Short token_emb payload in {path}")
        arr = array.array("f")
        arr.frombytes(raw)
    return {"vocab_size": int(vocab), "d_model": int(d_model), "n_layers": int(n_layers), "tied": int(tied)}, arr


def _build_gpt2_byte_decoder() -> Dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_DEC = _build_gpt2_byte_decoder()


def _decode_bpe_token(raw: bytes) -> str:
    s = raw.decode("utf-8", errors="replace")
    if not s or not all(ch in _GPT2_BYTE_DEC for ch in s):
        return s
    try:
        return bytes(_GPT2_BYTE_DEC[ch] for ch in s).decode("utf-8", errors="replace")
    except Exception:
        return s


def load_silbpe_tokens(path: Path) -> Tuple[List[bytes], Dict[bytes, int]]:
    with path.open("rb") as f:
        magic_b = f.read(4)
        if len(magic_b) != 4:
            raise ValueError(f"Short BPE file: {path}")
        (magic,) = struct.unpack("<I", magic_b)
        if magic == BPE1_MAGIC:
            vocab, num_merges = struct.unpack("<ii", f.read(8))
            left = array.array("H")
            left.frombytes(f.read(num_merges * 2))
            right = array.array("H")
            right.frombytes(f.read(num_merges * 2))
            toks: List[bytes] = [b"<eos>"] + [bytes([i]) for i in range(256)]
            for i in range(num_merges):
                if len(toks) >= vocab:
                    break
                l_id, r_id = int(left[i]), int(right[i])
                lb = toks[l_id] if l_id < len(toks) else b""
                rb = toks[r_id] if r_id < len(toks) else b""
                toks.append(lb + rb)
            while len(toks) < vocab:
                toks.append(b"")
        elif magic == BPE2_MAGIC:
            hdr = struct.unpack("<8i", f.read(32))
            vocab = hdr[1]
            f.read(vocab)
            f.read(vocab * 4)
            lens = array.array("i")
            lens.frombytes(f.read(vocab * 4))
            toks = [f.read(int(ln)) if ln > 0 else b"" for ln in lens]
        else:
            raise ValueError(f"Unknown BPE magic {hex(magic)} in {path}")
    tok_to_id: Dict[bytes, int] = {}
    for idx, b in enumerate(toks):
        if b and b not in tok_to_id:
            tok_to_id[b] = idx
    return toks, tok_to_id


def greedy_encode(text: str, tok_to_id: Dict[bytes, int], max_len: int = 32) -> List[int]:
    data = text.encode("utf-8", errors="ignore")
    out: List[int] = []
    pos, n = 0, len(data)
    while pos < n:
        end = min(n, pos + max_len)
        hit = -1
        while end > pos:
            tid = tok_to_id.get(data[pos:end], -1)
            if tid >= 0:
                hit = tid
                break
            end -= 1
        if hit >= 0:
            out.append(hit)
            pos = end
        else:
            pos += 1
    return out


def percentile(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * p / 100.0
    lo = int(math.floor(idx))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def pearson(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = sum((a - mx) ** 2 for a in xs)
    dy = sum((b - my) ** 2 for b in ys)
    den = math.sqrt(dx * dy)
    return (num / den) if den > 1e-12 else 0.0


def top_sv_power(rows: List[List[float]], d: int, k: int = 4, iters: int = 12) -> Tuple[List[float], float, List[float]]:
    """Compute top-k singular values & top-1 right singular vector via deflated power iteration."""
    m = len(rows)
    tot_sq = sum(v * v for r in rows for v in r)
    if m == 0 or tot_sq <= 1e-24:
        return [0.0] * k, 0.0, [0.0] * d
    work = [r[:] for r in rows]
    svals: List[float] = []
    v1_out: List[float] = [0.0] * d
    for comp in range(k):
        v = [math.sin((j + 1) * (comp + 1.6180339)) for j in range(d)]
        vn = math.sqrt(sum(x * x for x in v)) or 1.0
        v = [x / vn for x in v]
        sv = 0.0
        u = [0.0] * m
        for _ in range(iters):
            u = [sum(work[i][j] * v[j] for j in range(d)) for i in range(m)]
            nv = [0.0] * d
            for i in range(m):
                ui = u[i]
                if ui != 0.0:
                    wr = work[i]
                    for j in range(d):
                        nv[j] += ui * wr[j]
            sv = math.sqrt(sum(x * x for x in nv))
            if sv <= 1e-12:
                break
            inv = 1.0 / sv
            v = [x * inv for x in nv]
        svals.append(math.sqrt(sv) if sv > 0.0 else 0.0)
        if comp == 0:
            v1_out = v[:]
        if sv > 1e-12:
            un = math.sqrt(sum(x * x for x in u)) or 1.0
            u = [x / un for x in u]
            sigma = math.sqrt(sv)
            for i in range(m):
                c = sigma * u[i]
                wr = work[i]
                for j in range(d):
                    wr[j] -= c * v[j]
    return svals, tot_sq, v1_out


def audit_pairs(
    pairs_path: Path, max_pairs: int, tok_to_id: Dict[bytes, int],
    radial: List[float], dnorm: List[float], svd1: List[float],
) -> Dict[str, object]:
    r_ok, n_ok, s_ok, ldiffs, rdiffs = [], [], [], [], []
    with pairs_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(r_ok) >= max_pairs:
                break
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ch = str(row.get("chosen") or row.get("positive") or "")
            rj = str(row.get("rejected") or row.get("negative") or "")
            if not ch or not rj:
                continue
            ct = greedy_encode(ch, tok_to_id)
            rt = greedy_encode(rj, tok_to_id)
            if not ct or not rt:
                continue
            dr = sum(radial[t] for t in ct) / len(ct) - sum(radial[t] for t in rt) / len(rt)
            dn = sum(dnorm[t] for t in ct) / len(ct) - sum(dnorm[t] for t in rt) / len(rt)
            ds = sum(svd1[t] for t in ct) / len(ct) - sum(svd1[t] for t in rt) / len(rt)
            r_ok.append(1.0 if dr > 0.0 else 0.0)
            n_ok.append(1.0 if dn > 0.0 else 0.0)
            s_ok.append(1.0 if ds > 0.0 else 0.0)
            rdiffs.append(dr)
            ldiffs.append(float(len(ct) - len(rt)))
    n = len(r_ok)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "radial_acc_pct": round(100.0 * sum(r_ok) / n, 2),
        "dnorm_acc_pct": round(100.0 * sum(n_ok) / n, 2),
        "svd1_acc_pct": round(100.0 * sum(s_ok) / n, 2),
        "len_corr_radial": round(pearson(rdiffs, ldiffs), 4),
        "mean_len_diff_toks": round(sum(ldiffs) / n, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit pre/post-RL .sil checkpoints via embedding weight diffs.")
    ap.add_argument("--pre", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--bpe", required=True)
    ap.add_argument("--pairs", default="")
    ap.add_argument("--max-pairs", type=int, default=500)
    ap.add_argument("--top-k", type=int, default=15)
    ap.add_argument("--svd-rows", type=int, default=256)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    c_pre, e_pre = load_sil_token_emb(Path(args.pre))
    c_post, e_post = load_sil_token_emb(Path(args.post))
    vocab, d = c_pre["vocab_size"], c_pre["d_model"]
    if vocab != c_post["vocab_size"] or d != c_post["d_model"]:
        raise ValueError(f"Shape mismatch: {c_pre} vs {c_post}")
    toks, tok_to_id = load_silbpe_tokens(Path(args.bpe))

    frob_pre_sq = 0.0
    frob_de_sq = 0.0
    l2_de = [0.0] * vocab
    dnorm = [0.0] * vocab
    radial = [0.0] * vocab
    for i in range(vocab):
        off = i * d
        sp = sd = sdp = 0.0
        spost = 0.0
        for j in range(d):
            ep = e_pre[off + j]
            eq = e_post[off + j]
            dv = eq - ep
            sp += ep * ep
            spost += eq * eq
            sd += dv * dv
            sdp += dv * ep
        frob_pre_sq += sp
        frob_de_sq += sd
        np_ = math.sqrt(sp)
        nq_ = math.sqrt(spost)
        l2_de[i] = math.sqrt(sd)
        dnorm[i] = nq_ - np_
        radial[i] = (sdp / np_) if np_ > 1e-12 else 0.0

    frob_pre = math.sqrt(frob_pre_sq)
    frob_de = math.sqrt(frob_de_sq)
    rel_drift = frob_de / max(frob_pre, 1e-12)
    l2_sorted = sorted(l2_de)
    top_move = sorted(range(vocab), key=lambda i: l2_de[i], reverse=True)
    m_rows = min(max(16, args.svd_rows), vocab)
    sub_idx = top_move[:m_rows]
    sub_rows = [[e_post[i * d + j] - e_pre[i * d + j] for j in range(d)] for i in sub_idx]
    svals, sub_tot_sq, v1 = top_sv_power(sub_rows, d, k=8, iters=10)
    svd1 = [0.0] * vocab
    for i in range(vocab):
        off = i * d
        svd1[i] = sum((e_post[off + j] - e_pre[off + j]) * v1[j] for j in range(d))
    if pearson(svd1, radial) < 0.0:
        svd1 = [-x for x in svd1]
    cum_var = [round(100.0 * sum(s * s for s in svals[:kk]) / max(sub_tot_sq, 1e-24), 2) for kk in (1, 4, 8)]

    k = max(1, min(args.top_k, vocab))
    top_prom = sorted(range(vocab), key=lambda i: radial[i], reverse=True)[:k]
    top_supp = sorted(range(vocab), key=lambda i: radial[i])[:k]
    rows_fmt = lambda idxs, vals: [{"id": i, "tok": repr(_decode_bpe_token(toks[i])), "val": round(vals[i], 6)} for i in idxs]

    report: Dict[str, object] = {
        "pre": args.pre, "post": args.post, "vocab_size": vocab, "d_model": d,
        "frob_pre": round(frob_pre, 4), "frob_delta": round(frob_de, 4), "rel_drift": round(rel_drift, 6),
        "l2_quantiles": {f"p{p}": round(percentile(l2_sorted, p), 6) for p in (50, 90, 99)} | {"max": round(l2_sorted[-1], 6)},
        "top8_sv_sub": [round(s, 4) for s in svals],
        "sub_cum_var_pct": {"top1": cum_var[0], "top4": cum_var[1], "top8": cum_var[2], "rows": m_rows},
        "top_promoted": rows_fmt(top_prom, radial),
        "top_suppressed": rows_fmt(top_supp, radial),
        "top_movers": rows_fmt(top_move[:k], l2_de),
    }

    print(f"[RL-DIFF] {Path(args.pre).name} -> {Path(args.post).name}")
    print(f"  ||E_pre||_F={frob_pre:.3f} | ||dE||_F={frob_de:.4f} | rel_drift={rel_drift:.6f}")
    q = report["l2_quantiles"]
    print(f"  ||dE_i||_2: p50={q['p50']:.6f} p90={q['p90']:.6f} p99={q['p99']:.6f} max={q['max']:.6f}")
    print(f"  SVD (top-{m_rows} movers): top1={cum_var[0]:.2f}% top4={cum_var[1]:.2f}% top8={cum_var[2]:.2f}% | s1..4={report['top8_sv_sub'][:4]}")
    print("  Top promoted (radial):   " + ", ".join(f"{r['tok']}({r['val']:+.4f})" for r in report["top_promoted"][:15]))
    print("  Top suppressed (radial): " + ", ".join(f"{r['tok']}({r['val']:+.4f})" for r in report["top_suppressed"][:15]))
    print("  Top L2 movers:           " + ", ".join(f"{r['tok']}({r['val']:.4f})" for r in report["top_movers"][:15]))

    if args.pairs:
        pr = audit_pairs(Path(args.pairs), args.max_pairs, tok_to_id, radial, dnorm, svd1)
        report["pairwise"] = pr
        print(f"  Pairwise ({pr.get('count', 0)}): radial_acc={pr.get('radial_acc_pct')}% "
              f"dnorm_acc={pr.get('dnorm_acc_pct')}% svd1_acc={pr.get('svd1_acc_pct')}% "
              f"len_corr={pr.get('len_corr_radial')} mean_len_diff={pr.get('mean_len_diff_toks')}")
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
