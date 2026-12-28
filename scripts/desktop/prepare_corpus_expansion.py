#!/usr/bin/env python3
"""Phase 3G: Human-only data expansion + BPB-rebalanced Stage 2 & Stage 3 shards for Shale v7.

Strict standing rules:
  - Anti-collapse: human-authored, permissive data ONLY. Explicitly skips
    mega-math-synthetic, Nemotron-CC-Math, and Dolmino synthetic subsets.
  - Zero test leakage: exact normalized + 80-char prefix dedup against
    arc_easy_test, gsm8k_test, mbpp_test, piqa_valid, hellaswag_valid,
    and val_v7_balanced.txt. Keep PIQA & HellaSwag pure OOD (no train pulls).
  - Resumable & fast: uses aria2c multi-connection downloads + zstd/gzip +
    pyarrow parquet via PYTHONPATH=/mnt/f/shale-data/.pydeps.
"""

from __future__ import annotations

import argparse
import array
import concurrent.futures
import json
import multiprocessing
import os
import random
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.corpus_exp_domains import (  # noqa: E402, F401
    build_commonsense_science_howto,
    build_js_ts_clean,
    build_math_high_density_domain,
    build_sft_v3,
)
from _desktop_lib.corpus_exp_io import (  # noqa: E402, F401
    BAD_CODE_RE,
    CALC_TAG_RE,
    DATA_DIR,
    DOM_DIR,
    EVALS_DIR,
    GB,
    JS_TS_SIG_RE,
    MANIFEST_PATH,
    MB,
    NEW_DOMAINS_13_21,
    PYDEPS,
    RAW_EXP,
    REFUSAL_RE,
    REPO_ROOT,
    RLVR_DIR,
    SFT_DIR,
    SILBPE_PATH,
    SIL_TOK_MAGIC,
    SIL_TOK_VERSION,
    STAGE2_MIX_GB,
    STAGE3_MIX_GB,
    SYNTH_FORBIDDEN,
    TOKENIZER_JSON,
    V,
    V7_DIR,
    WORD_RE,
    WS_RE,
    build_leakage_sets,
    check_human_safe_url,
    clean_math_solution,
    download_file,
    extract_boxed,
    fetch_json,
    hf_parquet_urls,
    hf_tree_files,
    is_leaked,
    iter_compressed_jsonl,
    log,
    norm_key,
    read_parquet_rows,
    sha256_file,
)
from _desktop_lib.corpus_exp_rlvr import (  # noqa: E402, F401
    build_math_rlvr_and_sft,
    build_python_rlvr_and_sft,
    make_stdio_assert_tests,
)


def read_silbpe_vocab_size(path: Path) -> int:
    with path.open("rb") as f:
        hdr = f.read(16)
    _magic, _ver, vocab_size, _flags = struct.unpack("<4I", hdr)
    return int(vocab_size)


def sample_domain_chunks(path: Path, start_frac: float, want_bytes: int, chunk_bytes: int = 256 * 1024) -> List[bytes]:
    if not path.exists() or want_bytes <= 0:
        return []
    sz = path.stat().st_size
    if sz <= 0:
        return []
    start = int(sz * start_frac)
    if start >= sz:
        start = 0
    chunks: List[bytes] = []
    got = 0
    with path.open("rb") as f:
        f.seek(start)
        while got < want_bytes:
            take = min(chunk_bytes, want_bytes - got)
            data = f.read(take)
            if not data:
                if got == 0:
                    f.seek(0)
                    continue
                break
            chunks.append(data)
            got += len(data)
    return chunks


def build_hf_to_silbpe_lut(tokenizer_json_path: Path, silbpe_path: Path) -> List[int]:
    """Build exact bijection LUT mapping raw HF tokenizer.json IDs -> shale_32k_v7.silbpe IDs."""
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(str(tokenizer_json_path))
    hf_vocab = tok.get_vocab()
    with silbpe_path.open("rb") as f:
        hdr = struct.unpack("<Iiiiiiiii", f.read(36))
        vocab_size = int(hdr[2])
        f.read(vocab_size + 4 * vocab_size)
        lens = struct.unpack(f"<{vocab_size}i", f.read(4 * vocab_size))
        sil_toks = [f.read(l).decode("utf-8") for l in lens]
    lut = [0] * vocab_size
    for sil_id, s in enumerate(sil_toks):
        lut[int(hf_vocab[s])] = sil_id
    assert len(set(lut)) == vocab_size, "HF->silbpe LUT is not a bijection!"
    assert lut[0] == 0, f"Expected lut[0]==0, got {lut[0]}"
    return lut


_OSI_LICENSE_SHINGLE_RE = re.compile(
    r"(?:licensed under the apache license|permission is hereby granted free of charge|"
    r"redistribution and use in source and binary forms|gnu general public license|"
    r"without warranty of any kind|the software is provided as is|"
    r"may not use this file|except in compliance with the license|obtain a copy of the license|"
    r"www apache org licenses|unless required by applicable law|"
    r"agreed to in writing software|software distributed under the license|"
    r"distributed on an as is basis|warranties or conditions of any kind|"
    r"either express or implied see the license|specific language governing permissions|apache license version 2)"
)


def build_val_16grams(step: int = 4) -> Set[Tuple[str, ...]]:
    """Build 16-word shingle set from val_v7_balanced.txt for pre-encode overlap scrubbing."""
    val_p = V7_DIR / "val_v7_balanced.txt"
    if not val_p.exists():
        return set()
    words = WORD_RE.findall(val_p.read_text(encoding="utf-8", errors="ignore").lower())
    if len(words) < 16:
        return set()
    grams: Set[Tuple[str, ...]] = set()
    skipped_osi = 0
    for i in range(0, len(words) - 15, step):
        sh = tuple(words[i : i + 16])
        if _OSI_LICENSE_SHINGLE_RE.search(" ".join(sh)):
            skipped_osi += 1
            continue
        grams.add(sh)
    log(f"[VAL-SCRUB] Loaded {len(grams):,} 16-word val shingles (step={step}, skipped_osi={skipped_osi})")
    return grams


def scrub_val_overlaps(text: str, val_grams: Set[Tuple[str, ...]]) -> Tuple[str, int]:
    """Drop any \\n\\n-delimited block containing a 16-word shingle matching val_v7_balanced.txt."""
    if not val_grams:
        return text, 0
    blocks = text.split("\n\n")
    kept: List[str] = []
    dropped = 0
    for blk in blocks:
        if not blk.strip():
            continue
        words = WORD_RE.findall(blk.lower())
        hit = False
        if len(words) >= 16:
            for i in range(0, len(words) - 15, 4):
                if tuple(words[i : i + 16]) in val_grams:
                    hit = True
                    break
        if hit:
            dropped += 1
        else:
            kept.append(blk)
    return "\n\n".join(kept), dropped


_SCRUB_VAL_GRAMS: Set[Tuple[str, ...]] = set()
_SCRUB_FORUM_META: bool = False
_FORUM_META_RE = re.compile(
    r"(?:don'?t have (?:enough |the )?reputation|"
    r"reputation to (?:comment|post|upvote|vote)|"
    r"not sure (?:my|if the) title is|"
    r"sorry if this is a (?:stupid|basic|duplicate) question|"
    r"(?:marked|closed|closing|flagged) as (?:a )?duplicate|"
    r"\b(?:up|down)vot(?:e|ed|es|ing)\b|"
    r"\baccepted answer\b|"
    r"\baccept (?:my|this|the) answer\b|"
    r"\bflag this (?:post|question|answer)\b|"
    r"closed as off[- ]topic|"
    r"off[- ]topic for stack\s*(?:overflow|exchange))",
    re.IGNORECASE,
)


def _strip_forum_meta_text(text: str) -> str:
    if not _FORUM_META_RE.search(text):
        return text
    out_lines: List[str] = []
    for ln in text.split("\n"):
        if not _FORUM_META_RE.search(ln):
            out_lines.append(ln)
            continue
        sents = re.split(r"(?<=[.!?])\s+", ln)
        kept = [s for s in sents if not _FORUM_META_RE.search(s)]
        if kept:
            out_lines.append(" ".join(kept))
    return "\n".join(out_lines)


def _load_sft_replay_bytes(sft_path: Path) -> bytes:
    """Load SFT replay text as UTF-8 bytes from either legacy .txt or structured .jsonl."""
    if sft_path.suffix.lower() != ".jsonl":
        return sft_path.read_bytes()
    parts: List[str] = []
    with sft_path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ls = ln.strip()
            if not ls:
                continue
            try:
                obj = json.loads(ls)
            except Exception:
                continue
            p = str(obj.get("prompt", ""))
            r = str(obj.get("response", obj.get("completion", "")))
            if p and r:
                parts.append(f"{p}{r}\n\n")
    return "".join(parts).encode("utf-8")


def _scrub_chunk_bytes(blob: bytes) -> Tuple[str, int]:
    """Worker helper for copy-on-write forked val-overlap and forum-meta scrubbing."""
    txt = blob.decode("utf-8", errors="ignore")
    if _SCRUB_FORUM_META:
        txt = _strip_forum_meta_text(txt)
    if not _SCRUB_VAL_GRAMS:
        return txt, 0
    return scrub_val_overlaps(txt, _SCRUB_VAL_GRAMS)


def encode_siltok_interleaved(
    out_path: Path,
    mix_gb: Dict[str, float],
    start_frac_map: Dict[str, float],
    sft_path: Optional[Path] = None,
    sft_target_frac: float = 0.0,
    seed: int = 202613,
    val_grams: Optional[Set[Tuple[str, ...]]] = None,
    scrub_forum_meta: bool = False,
) -> Dict[str, Any]:
    """Encode interleaved chunks into a u16 .siltok binary matching load_tok_cache_mmap()."""
    from tokenizers import Tokenizer  # type: ignore

    try:
        import numpy as np  # type: ignore
        lut_np = None
    except ImportError:
        np = None  # type: ignore
        lut_np = None

    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    vocab_size = read_silbpe_vocab_size(SILBPE_PATH)
    assert vocab_size <= 65535, f"u16 .siltok requires vocab <= 65535, got {vocab_size}"
    hf_to_sil = build_hf_to_silbpe_lut(TOKENIZER_JSON, SILBPE_PATH)
    if np is not None:
        lut_np = np.asarray(hf_to_sil, dtype=np.uint16)
    eos_id = 0

    rng = random.Random(seed)
    pool: List[Tuple[str, bytes]] = []
    per_dom_bytes: Dict[str, int] = {}
    for fname, gb in mix_gb.items():
        p = DOM_DIR / fname
        want = int(gb * GB)
        sf = start_frac_map.get(fname, 0.0)
        chs = sample_domain_chunks(p, sf, want)
        per_dom_bytes[fname] = sum(len(c) for c in chs)
        for c in chs:
            pool.append((fname, c))

    if sft_path and sft_path.exists() and sft_target_frac > 0.0:
        base_b = sum(per_dom_bytes.values())
        want_sft = int(base_b * sft_target_frac / max(0.05, 1.0 - sft_target_frac))
        raw_sft = _load_sft_replay_bytes(sft_path)
        sft_got = 0
        while sft_got < want_sft and raw_sft:
            take = min(256 * 1024, want_sft - sft_got)
            off = sft_got % max(1, len(raw_sft))
            sl = raw_sft[off : off + take]
            if not sl:
                break
            pool.append(("sft_v3", sl))
            sft_got += len(sl)
        per_dom_bytes["sft_v3"] = sft_got

    rng.shuffle(pool)
    tmp = out_path.with_suffix(".siltok.part")
    n_tok = 0
    val_docs_dropped = 0
    t0 = time.time()

    use_fork = (bool(val_grams) or scrub_forum_meta) and len(pool) >= 64 and ("fork" in multiprocessing.get_all_start_methods())
    global _SCRUB_VAL_GRAMS, _SCRUB_FORUM_META
    _SCRUB_VAL_GRAMS = val_grams if val_grams else set()
    _SCRUB_FORUM_META = scrub_forum_meta
    n_workers = min(8, os.cpu_count() or 4)
    macro_batch = 64
    next_log = 2000

    def _encode_and_write(out_fh: Any, batch_texts: List[str]) -> int:
        if not batch_texts:
            return 0
        encs = tok.encode_batch(batch_texts)
        if np is not None and lut_np is not None:
            parts = []
            eos_arr = np.array([eos_id], dtype=np.int64)
            for e in encs:
                if e.ids:
                    parts.append(np.asarray(e.ids, dtype=np.int64))
                parts.append(eos_arr)
            if not parts:
                return 0
            all_ids = np.concatenate(parts)
            mapped = lut_np[all_ids]
            out_fh.write(mapped.tobytes())
            return int(mapped.size)
        arr = array.array("H")
        for e in encs:
            arr.extend(hf_to_sil[tid] for tid in e.ids)
            arr.append(eos_id)
        out_fh.write(arr.tobytes())
        return len(arr)

    executor = (
        concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("fork"),
        )
        if use_fork
        else None
    )
    try:
        with tmp.open("wb") as out:
            out.write(struct.pack("<4IQ", SIL_TOK_MAGIC, SIL_TOK_VERSION, vocab_size, 2, 0))
            for start in range(0, len(pool), macro_batch):
                blobs = [blob for _dom, blob in pool[start : start + macro_batch]]
                if executor is not None:
                    scrubbed = list(executor.map(_scrub_chunk_bytes, blobs))
                elif val_grams or scrub_forum_meta:
                    scrubbed = [_scrub_chunk_bytes(b) for b in blobs]
                else:
                    scrubbed = [(b.decode("utf-8", errors="ignore"), 0) for b in blobs]

                batch_texts: List[str] = []
                for txt, d in scrubbed:
                    val_docs_dropped += d
                    if txt.strip():
                        batch_texts.append(txt)
                n_tok += _encode_and_write(out, batch_texts)

                done = min(len(pool), start + macro_batch)
                if done >= next_log:
                    log(f"  [ENC {out_path.name}] {done}/{len(pool)} chunks -> {n_tok/1e6:.1f}M tok | val_drop={val_docs_dropped} ({time.time()-t0:.1f}s)")
                    next_log += 2000
            out.seek(0)
            out.write(struct.pack("<4IQ", SIL_TOK_MAGIC, SIL_TOK_VERSION, vocab_size, 2, n_tok))
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        _SCRUB_VAL_GRAMS = set()
        _SCRUB_FORUM_META = False

    tmp.replace(out_path)
    dt = time.time() - t0
    log(f"[SILTOK] Wrote {out_path}: {n_tok:,} tokens ({out_path.stat().st_size/GB:.2f} GB) | val_docs_dropped={val_docs_dropped} in {dt:.1f}s")
    return {
        "path": str(out_path),
        "tokens": n_tok,
        "bytes": out_path.stat().st_size,
        "vocab_size": vocab_size,
        "elapsed_sec": round(dt, 1),
        "val_docs_dropped": val_docs_dropped,
        "per_domain_bytes": per_dom_bytes,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-encode", action="store_true")
    ap.add_argument("--anneal-only", action="store_true", help="Only rebuild pretrain_v7_stage3_anneal_32k.siltok with domains 13-21 & val scrubbing")
    ap.add_argument("--target-rlvr", type=int, default=5500)
    ap.add_argument("--math-gb", type=float, default=2.0)
    ap.add_argument("--howto-gb", type=float, default=1.6)
    ap.add_argument("--jsts-gb", type=float, default=0.40)
    args = ap.parse_args()

    if args.anneal_only:
        manifest: Dict[str, Any] = {}
        if MANIFEST_PATH.exists():
            try:
                manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        val_grams = build_val_16grams(step=4)
        s3_start = {fname: 0.58 for fname in STAGE3_MIX_GB}
        for new_f in ("10_math_high_density.txt", "11_commonsense_science_howto.txt", "12_js_ts_clean.txt"):
            s3_start[new_f] = 0.55
        for new_f in NEW_DOMAINS_13_21:
            s3_start[new_f] = 0.0
        manifest["stage3_siltok"] = encode_siltok_interleaved(
            V7_DIR / "pretrain_v7_stage3_anneal_32k.siltok",
            STAGE3_MIX_GB, s3_start,
            sft_path=SFT_DIR / "sft_v7_balanced_v3.txt",
            sft_target_frac=0.07,
            seed=20261303,
            val_grams=val_grams,
        )
        manifest["stage3_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log(f"[DONE] Updated stage3_siltok in {MANIFEST_PATH}")
        return 0

    RAW_EXP.mkdir(parents=True, exist_ok=True)
    exact, prefixes = build_leakage_sets()

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "strict human-only anti-collapse (zero synthetic math/text); zero test leakage",
    }

    manifest["python_rlvr"] = build_python_rlvr_and_sft(exact, prefixes, target_rlvr=args.target_rlvr)
    manifest["math_rlvr"] = build_math_rlvr_and_sft(exact, prefixes)
    manifest["dom_10_math_high_density"] = build_math_high_density_domain(exact, prefixes, target_gb=args.math_gb)
    dom11, sci_sft = build_commonsense_science_howto(exact, prefixes, target_gb=args.howto_gb)
    manifest["dom_11_commonsense_science_howto"] = dom11
    manifest["dom_12_js_ts_clean"] = build_js_ts_clean(exact, prefixes, target_gb=args.jsts_gb)
    manifest["sft_v3"] = build_sft_v3(sci_sft)

    if not args.skip_encode:
        val_grams = build_val_16grams(step=4)
        s2_start = {fname: 0.15 for fname in STAGE2_MIX_GB}
        for new_f in ("10_math_high_density.txt", "11_commonsense_science_howto.txt", "12_js_ts_clean.txt"):
            s2_start[new_f] = 0.0
        s3_start = {fname: 0.58 for fname in STAGE3_MIX_GB}
        for new_f in ("10_math_high_density.txt", "11_commonsense_science_howto.txt", "12_js_ts_clean.txt"):
            s3_start[new_f] = 0.55
        for new_f in NEW_DOMAINS_13_21:
            s3_start[new_f] = 0.0

        manifest["stage2_siltok"] = encode_siltok_interleaved(
            V7_DIR / "pretrain_v7_stage2_rebal_32k.siltok",
            STAGE2_MIX_GB, s2_start, seed=20261302,
            val_grams=val_grams,
        )
        manifest["stage3_siltok"] = encode_siltok_interleaved(
            V7_DIR / "pretrain_v7_stage3_anneal_32k.siltok",
            STAGE3_MIX_GB, s3_start,
            sft_path=SFT_DIR / "sft_v7_balanced_v3.txt",
            sft_target_frac=0.07,
            seed=20261303,
            val_grams=val_grams,
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Saved audit manifest -> {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
