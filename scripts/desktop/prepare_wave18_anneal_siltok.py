#!/usr/bin/env python3
"""Build Wave 18 S=8192 cooldown shard (pretrain_v7_wave18_anneal_32k.siltok).

Pure CPU-only (~2 min, RAYON_NUM_THREADS capped gently). Zero GPU calls.
Combines:
  - ~93% (~790M tok) strictly unseen tail of pretrain_v7_wave18_8k_32k.siltok
    starting at EOS boundary >= 983,040,000 (step 15,000 * 65,536 tok/step)
  - ~7% (~60M tok) SFT + <think> replay from sft_v7_balanced_v11.jsonl and
    sft_think_v5.jsonl interleaved uniformly at EOS=0 doc boundaries.
Verifies val/eval 16-word shingle overlap == 0/500.
"""

from __future__ import annotations

import argparse
import array
import json
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import prepare_corpus_expansion as P  # noqa: E402
import prepare_pretrain_siltok as PS  # noqa: E402
import prepare_wave18_8k_siltok as W18  # noqa: E402

DATA_DIR = Path("/mnt/f/shale-data")
SRC_SILTOK = P.V7_DIR / "pretrain_v7_wave18_8k_32k.siltok"
SFT_PATH = P.V7_DIR / "sft" / "sft_v7_balanced_v11.jsonl"
THINK_PATH = P.V7_DIR / "sft" / "sft_think_v5.jsonl"
OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave18_anneal_32k.siltok"
OUT_MANIFEST = P.V7_DIR / "wave18_anneal_manifest.json"


def read_sltk_meta(path: Path) -> Tuple[int, int, int]:
    """Return (header_bytes, vocab_size, n_tokens) for SLTK v1 u16 (<4IQ)."""
    file_sz = path.stat().st_size
    with path.open("rb") as f:
        hdr = f.read(24)
    if len(hdr) != 24:
        raise RuntimeError(f"Short SLTK header in {path}: {len(hdr)} bytes")
    magic, ver, vocab_sz, dtype, n_tok = struct.unpack("<4IQ", hdr)
    if magic != P.SIL_TOK_MAGIC or dtype != 2 or 24 + int(n_tok) * 2 != file_sz:
        raise RuntimeError(f"Invalid SLTK u16 header in {path}: magic={hex(magic)} ver={ver} dtype={dtype} n_tok={n_tok} bytes={file_sz}")
    return 24, int(vocab_sz), int(n_tok)


def interleave_eos_chunks(
    pretrain_u16: array.array,
    sft_u16: array.array,
    chunk_toks: int = 16384,
    eos_id: int = 0,
) -> array.array:
    """Interleave sft_u16 uniformly into pretrain_u16 at EOS boundaries."""
    if not sft_u16:
        return pretrain_u16
    if not pretrain_u16:
        return sft_u16
    p_chunks: List[Tuple[int, int]] = []
    start = 0
    n_p = len(pretrain_u16)
    while start < n_p:
        end = min(n_p, start + chunk_toks)
        while end < n_p and pretrain_u16[end - 1] != eos_id:
            end += 1
        p_chunks.append((start, end))
        start = end

    s_chunks: List[Tuple[int, int]] = []
    start = 0
    n_s = len(sft_u16)
    target_sc = max(1, n_s // max(1, len(p_chunks)))
    while start < n_s:
        end = min(n_s, start + target_sc)
        while end < n_s and sft_u16[end - 1] != eos_id:
            end += 1
        s_chunks.append((start, end))
        start = end

    out = array.array("H")
    s_idx = 0
    n_pc = len(p_chunks)
    for i, (ps, pe) in enumerate(p_chunks):
        out.extend(pretrain_u16[ps:pe])
        # Emit proportional SFT chunks to spread evenly across full cooldown
        want_s = int(round(((i + 1) * len(s_chunks)) / n_pc))
        while s_idx < want_s and s_idx < len(s_chunks):
            ss, se = s_chunks[s_idx]
            out.extend(sft_u16[ss:se])
            s_idx += 1
    while s_idx < len(s_chunks):
        ss, se = s_chunks[s_idx]
        out.extend(sft_u16[ss:se])
        s_idx += 1
    return out


def _format_sft_row(obj: Dict[str, Any]) -> str:
    p = str(obj.get("prompt", obj.get("user", ""))).strip()
    r = str(obj.get("response", obj.get("assistant", obj.get("chosen", "")))).strip()
    if not p or not r:
        return ""
    return f"User: {p}\nAssistant: {r}"


def encode_sft_pool(
    paths: List[Path],
    target_tokens: int,
    seed: int = 20261803,
    encode_fn: Optional[Callable[[List[str]], List[List[int]]]] = None,
    eos_id: int = 0,
    max_epochs: int = 2,
) -> Tuple[array.array, Dict[str, Any]]:
    docs: List[str] = []
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                txt = _format_sft_row(json.loads(ln))
                if txt:
                    docs.append(txt)
    if not docs:
        return array.array("H"), {"docs": 0, "tokens": 0, "epochs": 0}

    lut = None
    if encode_fn is None:
        from tokenizers import Tokenizer  # type: ignore

        tok = Tokenizer.from_file(str(P.TOKENIZER_JSON))
        lut = P.build_hf_to_silbpe_lut(P.TOKENIZER_JSON, P.SILBPE_PATH)

        def _enc(texts: List[str]) -> List[List[int]]:
            return [e.ids for e in tok.encode_batch(texts)]

        encode_fn = _enc

    rng = random.Random(seed)
    out = array.array("H")
    epochs_done = 0
    for ep in range(max_epochs):
        if len(out) >= target_tokens:
            break
        rng.shuffle(docs)
        epochs_done = ep + 1
        for off in range(0, len(docs), 256):
            batch = docs[off : off + 256]
            id_lists = encode_fn(batch)
            for ids in id_lists:
                if lut is not None:
                    out.extend(lut[i] for i in ids)
                else:
                    out.extend(ids)
                out.append(eos_id)
            if len(out) >= target_tokens:
                break
    return out, {"docs_pool": len(docs), "tokens": len(out), "epochs_used": epochs_done}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Wave 18 cooldown .siltok shard (CPU-only).")
    ap.add_argument("--src-siltok", default=str(SRC_SILTOK))
    ap.add_argument("--sft", action="append", default=[])
    ap.add_argument("--out", default=str(OUT_SILTOK))
    ap.add_argument("--manifest", default=str(OUT_MANIFEST))
    ap.add_argument("--start-tok", type=int, default=983_040_000, help="15,000 * 65,536")
    ap.add_argument("--pretrain-toks", type=int, default=790_000_000)
    ap.add_argument("--sft-toks", type=int, default=60_000_000)
    ap.add_argument("--audit-windows", type=int, default=500)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)

    os.environ["RAYON_NUM_THREADS"] = str(max(1, args.threads))
    t0 = time.time()
    src_p = Path(args.src_siltok)
    out_p = Path(args.out)
    hlen, vocab_sz, n_total = read_sltk_meta(src_p)
    start_tok = min(max(0, args.start_tok), max(0, n_total - 1))
    print(f"[W18-ANN] Source {src_p.name}: hlen={hlen} vocab={vocab_sz} total={n_total:,} | start_tok={start_tok:,}", flush=True)

    pre = array.array("H")
    read_cnt = min(args.pretrain_toks + 65536, n_total - start_tok)
    with src_p.open("rb") as f:
        f.seek(hlen + start_tok * 2)
        raw = f.read(read_cnt * 2)
    pre.frombytes(raw)
    # Skip forward to first EOS=0 boundary so we don't start mid-document
    skip = 0
    while skip < min(len(pre), 32768) and pre[skip] != 0:
        skip += 1
    if skip < len(pre) and pre[skip] == 0:
        skip += 1
    pre = pre[skip : skip + args.pretrain_toks]
    print(f"[W18-ANN] Loaded {len(pre):,} unseen tail tokens (skipped {skip} to EOS)", flush=True)

    sft_paths = [Path(x) for x in args.sft] if args.sft else [SFT_PATH, THINK_PATH]
    sft_arr, sft_info = encode_sft_pool(sft_paths, target_tokens=args.sft_toks)
    print(f"[W18-ANN] Encoded SFT pool: {sft_info}", flush=True)

    merged = interleave_eos_chunks(pre, sft_arr, chunk_toks=16384, eos_id=0)
    del pre, sft_arr
    tmp = out_p.with_suffix(".siltok.part")
    with tmp.open("wb") as f:
        W18.write_sltk_header(f, vocab_sz, len(merged))
        merged.tofile(f)
    tmp.replace(out_p)
    n_out = len(merged)
    del merged

    grams = W18.build_val_and_eval_16grams()
    audit = PS.preflight_audit(out_p, grams, n_windows=args.audit_windows)
    if audit.get("val_overlap_hits", 0) != 0:
        raise RuntimeError(f"Cooldown shard failed val/eval audit: {audit}")

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_siltok": str(src_p),
        "start_tok": start_tok + skip,
        "pretrain_target_toks": args.pretrain_toks,
        "sft": sft_info,
        "sft_sources": [str(p) for p in sft_paths],
        "output_path": str(out_p),
        "output_tokens": n_out,
        "output_bytes": out_p.stat().st_size,
        "sft_pct": round(100.0 * sft_info["tokens"] / max(1, n_out), 2),
        "audit": audit,
        "sha256": P.sha256_file(out_p),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    Path(args.manifest).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[W18-ANN] DONE {out_p} | tokens={n_out:,} (sft={manifest['sft_pct']}%) | audit={audit} | {manifest['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
