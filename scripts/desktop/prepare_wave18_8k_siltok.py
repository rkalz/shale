#!/usr/bin/env python3
"""Build strictly unseen, human-only, long-context Wave 18 S=8192 `.siltok` shard.

100% CPU-only (zero GPU calls, RAYON_NUM_THREADS capped gently). Zero downloads,
zero synthetic/AI text, zero val/eval 16-word shingle overlap across all 7 slices.
"""

from __future__ import annotations

import argparse
import array
import gzip
import io
import json
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import prepare_corpus_expansion as P  # noqa: E402
import prepare_pretrain_siltok as PS  # noqa: E402
from _desktop_lib.corpus_base_common import (  # noqa: E402
    GEO_STUB_RE,
    is_clean_code,
    norm_code,
    norm_text,
)

GB = 1024 ** 3
DATA_DIR = Path("/mnt/f/shale-data")
RAW_DIR = P.V7_DIR / "raw"
RAW_ADDON = P.V7_DIR / "raw_addon"
EVALS_DIR = DATA_DIR / "evals"
DOM_W18_DIR = P.V7_DIR / "domains_w18"
OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave18_8k_32k.siltok"
OUT_MANIFEST = P.V7_DIR / "wave18_8k_manifest.json"
DELIM = "<|endoftext|>"

EXCLUDED_SE_SITES = {
    "diy.stackexchange.com",
    "cooking.stackexchange.com",
    "chemistry.stackexchange.com",
    "law.stackexchange.com",
}


def is_excluded_se_site(site: str) -> bool:
    s = (site or "").strip().lower()
    if not s or s in EXCLUDED_SE_SITES:
        return True
    return ".meta." in s or s.startswith("meta.") or s.endswith(".meta")


def add_text_16grams(text: str, out: Set[Tuple[str, ...]], step: int = 4) -> int:
    words = P.WORD_RE.findall((text or "").lower())
    if len(words) < 16:
        return 0
    skipped = 0
    for i in range(0, len(words) - 15, step):
        sh = tuple(words[i : i + 16])
        if P._OSI_LICENSE_SHINGLE_RE.search(" ".join(sh)):
            skipped += 1
            continue
        out.add(sh)
    return skipped


def has_16gram_overlap(text: str, grams: Set[Tuple[str, ...]], step: int = 4) -> bool:
    if not grams:
        return False
    words = P.WORD_RE.findall((text or "").lower())
    if len(words) < 16:
        return False
    for i in range(0, len(words) - 15, step):
        if tuple(words[i : i + 16]) in grams:
            return True
    return False


def build_val_and_eval_16grams(
    val_paths: Optional[Iterable[Path]] = None,
    evals_dir: Optional[Path] = None,
    step: int = 4,
) -> Set[Tuple[str, ...]]:
    grams: Set[Tuple[str, ...]] = set(P.build_val_16grams(step=step)) if val_paths is None else set()
    vp_list = list(val_paths) if val_paths is not None else [P.V7_DIR / "val_v7_balanced.txt", P.V7_DIR / "val_v7_ood.txt"]
    ev_dir = evals_dir if evals_dir is not None else EVALS_DIR
    skipped_osi = 0
    for vp in vp_list:
        if vp.exists() and (val_paths is not None or vp.name != "val_v7_balanced.txt"):
            skipped_osi += add_text_16grams(vp.read_text(encoding="utf-8", errors="ignore"), grams, step=step)
    eval_files = 0
    if ev_dir.exists():
        for jp in sorted(ev_dir.rglob("*.jsonl")):
            if "results" in jp.parts:
                continue
            eval_files += 1
            with jp.open("r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict):
                        parts = [str(obj.get(k, "")) for k in ("question", "prompt", "problem", "context", "story", "query", "ctx", "goal") if obj.get(k)]
                        if parts:
                            skipped_osi += add_text_16grams(" ".join(parts), grams, step=step)
    print(f"[VAL-EVAL-SCRUB] {len(grams):,} 16-word shingles (eval_files={eval_files}, skipped_osi={skipped_osi})", flush=True)
    return grams


def chunk_long_8k(text: str, seg_chars: int = 32000, max_chunks: int = 4, min_chars: int = 500) -> List[str]:
    norm = norm_text(text or "")
    if len(norm) < min_chars:
        return []
    if len(norm) <= seg_chars:
        return [norm]
    paras = [p.strip() for p in norm.split("\n\n") if p.strip()]
    out: List[str] = []
    cur: List[str] = []
    cur_len = 0
    for p in paras:
        plen = len(p)
        if cur and cur_len + plen + 2 > seg_chars:
            blk = "\n\n".join(cur)
            if len(blk) >= min_chars:
                out.append(blk)
                if len(out) >= max_chunks:
                    return out
            cur = []
            cur_len = 0
        if plen > seg_chars:
            for off in range(0, plen, seg_chars):
                seg = p[off : off + seg_chars].strip()
                if len(seg) >= min_chars:
                    out.append(seg)
                    if len(out) >= max_chunks:
                        return out
        else:
            cur.append(p)
            cur_len += plen + (2 if len(cur) > 1 else 0)
    if cur and len(out) < max_chunks:
        blk = "\n\n".join(cur)
        if len(blk) >= min_chars:
            out.append(blk)
    return out


def _iter_gz_objs(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _iter_zst_objs(path: Path) -> Iterable[Dict[str, Any]]:
    import zstandard as zstd  # type: ignore

    with path.open("rb") as f:
        reader = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(f), encoding="utf-8", errors="ignore")
        for ln in reader:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _domain_specs() -> List[Dict[str, Any]]:
    return [
        {"name": "w18_01_wikimedia_oer.txt", "target_gb": 1.10, "paths": [RAW_DIR / "cp_wikimedia_0000.json.gz"], "kind": "wikimedia"},
        {"name": "w18_02_se_stem_math.txt", "target_gb": 1.50,
         "paths": [RAW_ADDON / "se_0005.json.gz", RAW_ADDON / "se_0001.json.gz", RAW_ADDON / "se_0002.json.gz", RAW_ADDON / "se_0004.json.gz"],
         "caps_gb": [0.85, 0.25, 0.20, 0.20], "kind": "se"},
        {"name": "w18_03_stack_edu_fresh.txt", "target_gb": 1.50,
         "paths": [RAW_DIR / "stack_edu_0040.json.gz", RAW_DIR / "stack_edu_0060.json.gz"], "kind": "stack_edu"},
        {"name": "w18_04_arxiv_long.txt", "target_gb": 0.90, "paths": [RAW_DIR / "cp_arxiv_0004.json.gz"], "kind": "arxiv"},
        {"name": "w18_05_pes2o_long.txt", "target_gb": 0.60, "paths": [RAW_DIR / "cp_pes2o_00.jsonl.gz"], "skip_lines": 70000, "kind": "pes2o"},
        {"name": "w18_06_doab_books.txt", "target_gb": 0.60, "paths": [RAW_DIR / f"doab_{i:02d}.jsonl.gz" for i in range(15, 24)], "kind": "doab"},
        {"name": "w18_07_dclm_fresh.txt", "target_gb": 1.00, "paths": [RAW_ADDON / "dclm_05.jsonl.zst", RAW_ADDON / "dclm_06.jsonl.zst"], "kind": "dclm"},
    ]


def _update_len_hist(hist: Dict[str, int], n_chars: int) -> None:
    if n_chars >= 4000:
        hist["ge_4k"] += 1
    if n_chars >= 8000:
        hist["ge_8k"] += 1
    if n_chars >= 16000:
        hist["ge_16k"] += 1
    if n_chars >= 32000:
        hist["ge_32k"] += 1


def _extract_domain(spec: Dict[str, Any], out_dir: Path, grams: Set[Tuple[str, ...]], rebuild: bool) -> Dict[str, Any]:
    out_p = out_dir / spec["name"]
    target_b = int(spec["target_gb"] * GB)
    hist = {"ge_4k": 0, "ge_8k": 0, "ge_16k": 0, "ge_32k": 0}
    if not rebuild and out_p.exists() and out_p.stat().st_size >= 50 * 1024 * 1024:
        sz = out_p.stat().st_size
        print(f"[SKIP]  {spec['name']:<28} exists ({sz/GB:.3f} GB)", flush=True)
        return {"file": str(out_p), "bytes": sz, "docs": -1, "dropped": 0, "len_hist": hist, "skipped_existing": True}

    t0 = time.time()
    n_bytes = 0
    n_docs = 0
    dropped = 0
    kind = spec["kind"]
    caps = spec.get("caps_gb")
    skip_lines = int(spec.get("skip_lines", 0))
    tmp_p = out_p.with_suffix(".txt.part")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tmp_p.open("w", encoding="utf-8", newline="\n") as fp:
        for pi, sp in enumerate(spec["paths"]):
            if n_bytes >= target_b:
                break
            if not sp.exists():
                raise FileNotFoundError(f"Missing raw archive: {sp}")
            shard_cap = int(caps[pi] * GB) if caps else (target_b - n_bytes)
            shard_b = 0
            it_fn = _iter_zst_objs if kind == "dclm" else _iter_gz_objs
            seen = 0
            for obj in it_fn(sp):
                seen += 1
                if seen <= skip_lines:
                    continue
                if n_bytes >= target_b or shard_b >= shard_cap:
                    break
                docs: List[str] = []
                if kind == "wikimedia":
                    tx = str(obj.get("text") or "")
                    if not GEO_STUB_RE.search(tx[:350]):
                        docs = chunk_long_8k(tx, seg_chars=32000, max_chunks=4, min_chars=500)
                elif kind == "se":
                    meta = obj.get("metadata") or {}
                    site = str(meta.get("site") or meta.get("source") or obj.get("source") or "")
                    if not is_excluded_se_site(site):
                        tx = P._strip_forum_meta_text(norm_text(str(obj.get("text") or "")))
                        if 400 <= len(tx) <= 32000:
                            docs = [tx]
                elif kind == "stack_edu":
                    sc = obj.get("int_score")
                    if sc is None or sc >= 3:
                        code = norm_code(str(obj.get("text") or ""))
                        if len(code) <= 48000 and is_clean_code(code):
                            docs = [code]
                elif kind in ("arxiv", "doab"):
                    docs = chunk_long_8k(str(obj.get("text") or ""), seg_chars=32000, max_chunks=4, min_chars=1200)
                elif kind == "pes2o":
                    docs = chunk_long_8k(str(obj.get("text") or ""), seg_chars=32000, max_chunks=4, min_chars=1500)
                elif kind == "dclm":
                    prob = obj.get("fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob")
                    if prob is None or float(prob) >= 0.02:
                        tx = norm_text(str(obj.get("text") or ""))
                        if 700 <= len(tx) <= 32000 and not GEO_STUB_RE.search(tx[:350]):
                            docs = [tx]
                for d in docs:
                    if n_bytes >= target_b or shard_b >= shard_cap:
                        break
                    if has_16gram_overlap(d, grams):
                        dropped += 1
                        continue
                    blob = (d + f"\n{DELIM}\n").encode("utf-8")
                    fp.write(d + f"\n{DELIM}\n")
                    nb = len(blob)
                    n_bytes += nb
                    shard_b += nb
                    n_docs += 1
                    _update_len_hist(hist, len(d))
    tmp_p.replace(out_p)
    dt = time.time() - t0
    print(f"[DOM]   {spec['name']:<28} docs={n_docs:7,d} {n_bytes/GB:.3f} GB drop={dropped:,} ge16k={hist['ge_16k']:,} ({dt:.1f}s)", flush=True)
    return {"file": str(out_p), "bytes": n_bytes, "docs": n_docs, "dropped": dropped, "len_hist": hist, "elapsed_sec": round(dt, 1)}


def write_sltk_header(fh: Any, vocab_size: int, n_tok: int) -> None:
    fh.seek(0)
    fh.write(struct.pack("<4IQ", P.SIL_TOK_MAGIC, P.SIL_TOK_VERSION, int(vocab_size), 2, int(n_tok)))


def shuffle_docs_to_buckets(dom_files: List[Path], bucket_dir: Path, n_buckets: int = 32, seed: int = 20261801) -> Tuple[List[Path], int]:
    rng = random.Random(seed)
    bucket_dir.mkdir(parents=True, exist_ok=True)
    bpaths = [bucket_dir / f"b_{i:02d}.txt" for i in range(n_buckets)]
    bfps = [p.open("w", encoding="utf-8", newline="\n") for p in bpaths]
    total_docs = 0
    try:
        for df in dom_files:
            if not df.exists():
                continue
            cur: List[str] = []
            with df.open("r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if ln.strip() == DELIM:
                        if cur:
                            bfps[rng.randrange(n_buckets)].write("".join(cur) + f"{DELIM}\n")
                            total_docs += 1
                            cur = []
                    else:
                        cur.append(ln)
                if cur:
                    bfps[rng.randrange(n_buckets)].write("".join(cur) + f"{DELIM}\n")
                    total_docs += 1
    finally:
        for fp in bfps:
            fp.close()
    return bpaths, total_docs


def encode_w18_siltok(
    dom_files: List[Path],
    out_siltok: Path,
    tokenizer_json: Optional[Path] = None,
    silbpe_path: Optional[Path] = None,
    n_buckets: int = 32,
    batch_size: int = 128,
    encode_fn: Optional[Callable[[List[str]], List[List[int]]]] = None,
) -> Dict[str, Any]:
    os.environ.setdefault("RAYON_NUM_THREADS", "6")
    t0 = time.time()
    bdir = out_siltok.parent / f".tmp_{out_siltok.stem}_buckets"
    bpaths, total_docs = shuffle_docs_to_buckets(dom_files, bdir, n_buckets=n_buckets)
    print(f"[SHUF]  Shuffled {total_docs:,} full docs across {n_buckets} buckets ({time.time() - t0:.1f}s)", flush=True)

    np = None
    lut_np = None
    if encode_fn is None:
        from tokenizers import Tokenizer  # type: ignore
        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        tok_p = tokenizer_json or P.TOKENIZER_JSON
        bpe_p = silbpe_path or P.SILBPE_PATH
        tok = Tokenizer.from_file(str(tok_p))
        vocab_size = P.read_silbpe_vocab_size(bpe_p)
        lut = P.build_hf_to_silbpe_lut(tok_p, bpe_p)
        if np is not None:
            lut_np = np.asarray(lut, dtype=np.uint16)
        def _real_enc(texts: List[str]) -> List[List[int]]:
            return [e.ids for e in tok.encode_batch(texts)]
        encode_fn = _real_enc
        eos_id = 0
    else:
        vocab_size = 32768
        lut = None
        eos_id = 0

    tmp = out_siltok.with_suffix(".siltok.part")
    n_tok = 0
    docs_done = 0
    rng = random.Random(20261802)
    with tmp.open("wb") as out_fh:
        write_sltk_header(out_fh, vocab_size, 0)
        for bi, bp in enumerate(bpaths):
            docs: List[str] = []
            cur: List[str] = []
            with bp.open("r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if ln.strip() == DELIM:
                        if cur:
                            docs.append("".join(cur).strip())
                            cur = []
                    else:
                        cur.append(ln)
                if cur:
                    docs.append("".join(cur).strip())
            rng.shuffle(docs)
            for off in range(0, len(docs), batch_size):
                batch = [d for d in docs[off : off + batch_size] if d]
                if not batch:
                    continue
                id_lists = encode_fn(batch)
                if np is not None and lut_np is not None:
                    eos_arr = np.array([eos_id], dtype=np.int64)
                    parts = []
                    for ids in id_lists:
                        if ids:
                            parts.append(np.asarray(ids, dtype=np.int64))
                        parts.append(eos_arr)
                    mapped = lut_np[np.concatenate(parts)]
                    out_fh.write(mapped.tobytes())
                    n_tok += int(mapped.size)
                else:
                    arr = array.array("H")
                    for ids in id_lists:
                        if lut is not None:
                            arr.extend(lut[i] for i in ids)
                        else:
                            arr.extend(ids)
                        arr.append(eos_id)
                    out_fh.write(arr.tobytes())
                    n_tok += len(arr)
                docs_done += len(batch)
            bp.unlink(missing_ok=True)
            if (bi + 1) % 4 == 0 or bi + 1 == len(bpaths):
                dt = time.time() - t0
                print(f"[ENC]   bucket {bi+1:2d}/{len(bpaths)} | docs={docs_done:,}/{total_docs:,} | tok={n_tok:,} | {n_tok/max(1e-6,dt)/1e6:.2f}M tok/s", flush=True)
        write_sltk_header(out_fh, vocab_size, n_tok)
    try:
        bdir.rmdir()
    except OSError:
        pass
    tmp.replace(out_siltok)
    return {"path": str(out_siltok), "tokens": n_tok, "bytes": out_siltok.stat().st_size, "docs": docs_done, "vocab_size": vocab_size, "elapsed_sec": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build unseen human-only Wave 18 S=8192 .siltok shard (CPU-only).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild-domains", action="store_true")
    ap.add_argument("--skip-encode", action="store_true")
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--audit-windows", type=int, default=500)
    args = ap.parse_args()

    specs = _domain_specs()
    missing = [str(p) for s in specs for p in s["paths"] if not p.exists()]
    for req in (P.SILBPE_PATH, P.TOKENIZER_JSON):
        if not req.exists():
            missing.append(str(req))
    if missing:
        print(f"[ERROR] Missing required inputs: {missing}", file=sys.stderr)
        return 1
    if args.dry_run:
        tot_gb = sum(s["target_gb"] for s in specs)
        print(f"[DRY-RUN OK] All {sum(len(s['paths']) for s in specs)} raw archives + tokenizer exist | target={tot_gb:.2f} GB across {len(specs)} domains")
        for s in specs:
            print(f"  - {s['name']:<28} target={s['target_gb']:.2f} GB ({len(s['paths'])} shard(s))")
        return 0

    t0 = time.time()
    grams = build_val_and_eval_16grams(step=4)
    dom_stats: Dict[str, Any] = {}
    if not args.encode_only:
        for spec in specs:
            dom_stats[spec["name"]] = _extract_domain(spec, DOM_W18_DIR, grams, rebuild=args.rebuild_domains)
    if args.skip_encode:
        print("[DONE] --skip-encode complete.", flush=True)
        return 0

    dom_files = [DOM_W18_DIR / s["name"] for s in specs]
    enc_info = encode_w18_siltok(dom_files, OUT_SILTOK)
    audit_info = PS.preflight_audit(OUT_SILTOK, grams, n_windows=args.audit_windows)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% human/public-domain unseen local slices; zero synthetic/AI; val+eval 16-gram scrubbed",
        "domains": dom_stats,
        "encode": enc_info,
        "audit": audit_info,
        "sha256": P.sha256_file(OUT_SILTOK),
        "wave18_launch_hint": (
            "shale.exe --train F:\\shale-data\\v7\\pretrain_v7_wave18_8k_32k.siltok "
            "F:\\shale-data\\v7\\shale_32k_v7.silbpe F:\\shale-data\\models\\shale_moe15b_v7_w18_8k "
            "--tok-cache F:\\shale-data\\v7\\pretrain_v7_wave18_8k_32k.siltok "
            "--size moe1.5b --seq-len 8192 --rope-theta 300000 --opt normuon --lr 1.37e-4 --wd 0.0913 "
            "--init-from F:\\shale-data\\models\\shale_moe15b_v7_w16_wsm_fp32.sil"
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {OUT_SILTOK} ({enc_info['tokens']:,} tok) & manifest -> {OUT_MANIFEST}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
