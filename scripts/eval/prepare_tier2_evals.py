#!/usr/bin/env python3
"""Download & stage human-authored Tier-2 evaluation benchmarks on F:\\shale-data\\evals\\tier2\\.

Strictly human-authored, permissive datasets (zero AI-generated dumps, zero train/eval leakage):
  - arc_challenge_test.jsonl / _250.jsonl    (allenai/ai2_arc ARC-Challenge test; disjoint from train)
  - mmlu_fast.jsonl / mmlu_1k.jsonl          (cais/mmlu test; stratified 5/20 per 57 subjects)
  - ifeval_prompts.jsonl / _fast_150.jsonl   (google/IFEval; 541 prompts / stratified 150)
  - humaneval_plus.jsonl                     (evalplus/humanevalplus; 164 problems)
  - mbpp_plus.jsonl / _100.jsonl             (evalplus/mbppplus; disjoint from mbpp_train)
  - math_500.jsonl / _100.jsonl              (HuggingFaceH4/MATH-500; disjoint from math_rlvr_expanded)
  - niah_2048.jsonl                          (deterministic 20-item passkey needle over val_v7_balanced.txt)
  - manifest_tier2.json                      (counts, SHA-256 hashes, leakage audit)
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _eval_lib.tier2_mc_builders import (  # noqa: E402, F401
    MB,
    build_arc_challenge,
    build_mmlu,
    build_mmlu_law_only,
    build_mmlu_med_econ_only,
    download_file,
    fetch_json_url,
    load_hf_parquet_split,
    load_hf_raw_jsonl,
    log,
    norm_text,
    sha256_file,
    stratified_sample,
    write_jsonl,
)


def build_ifeval(cache_dir: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_raw_jsonl("google/IFEval", "ifeval_input_data.jsonl", cache_dir)
    rows: List[Dict[str, Any]] = []
    for r in raw:
        iids = list(r.get("instruction_id_list", []))
        kws = list(r.get("kwargs", []))
        clean_kws = []
        for k in kws:
            if isinstance(k, dict):
                clean_kws.append({kk: vv for kk, vv in k.items() if vv is not None})
            else:
                clean_kws.append({})
        rows.append({
            "id": f"ifeval_{r.get('key', len(rows))}",
            "prompt": str(r.get("prompt", "")).strip(),
            "instruction_id_list": iids,
            "kwargs": clean_kws,
            "primary_type": iids[0].split(":")[0] if iids else "unknown",
        })
    by_type: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_type[r["primary_type"]].append(r)
    rng = random.Random(2026)
    fast: List[Dict[str, Any]] = []
    for t in sorted(by_type.keys()):
        items = list(by_type[t])
        rng.shuffle(items)
        take = max(1, round(150 * len(items) / max(1, len(rows))))
        fast.extend(items[:take])
    if len(fast) > 150:
        fast = fast[:150]
    elif len(fast) < 150:
        used = {r["id"] for r in fast}
        rem = [r for r in rows if r["id"] not in used]
        rng.shuffle(rem)
        fast.extend(rem[: 150 - len(fast)])
    meta = {
        "full": write_jsonl(out_dir / "ifeval_prompts.jsonl", rows),
        "fast": write_jsonl(out_dir / "ifeval_fast_150.jsonl", fast),
    }
    log(f"[IFEval] full={len(rows)} fast={len(fast)}")
    return rows, meta


def _build_evalplus_test_code(entry_point: str, base_inputs: List[Any], plus_inputs: List[Any], ref_sol: str, assertion_code: str, is_humaneval: bool) -> str:
    """Store official EvalPlus test harness verbatim (fallback to base test if plus omitted)."""
    if assertion_code and assertion_code.strip():
        return assertion_code
    return ""


def build_humaneval_plus(cache_dir: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_parquet_split("evalplus/humanevalplus", None, "test", cache_dir)
    rows: List[Dict[str, Any]] = []
    for r in raw:
        tid = str(r.get("task_id", f"HumanEval/{len(rows)}"))
        prompt = str(r.get("prompt", ""))
        entry = str(r.get("entry_point", ""))
        test_code = str(r.get("test", ""))
        canon = str(r.get("canonical_solution", ""))
        rows.append({
            "id": tid.replace("/", "_"),
            "task_id": tid,
            "entry_point": entry,
            "prompt": prompt,
            "canonical_solution": canon,
            "test": test_code,
        })
    meta = {"full": write_jsonl(out_dir / "humaneval_plus.jsonl", rows)}
    log(f"[HumanEval+] full={len(rows)}")
    return rows, meta


def build_mbpp_plus(cache_dir: Path, out_dir: Path, rlvr_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_parquet_split("evalplus/mbppplus", None, "test", cache_dir)
    train_ids: Set[str] = set()
    train_prompts: Set[str] = set()
    mp = rlvr_dir / "mbpp_train.jsonl"
    if mp.exists():
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            train_ids.add(str(d.get("id", "")))
            train_prompts.add(norm_text(str(d.get("prompt", ""))))
    py_exp = rlvr_dir / "python_rlvr_expanded.jsonl"
    if py_exp.exists():
        for ln in py_exp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            train_ids.add(str(d.get("id", "")))
            train_prompts.add(norm_text(str(d.get("prompt", ""))))

    rows: List[Dict[str, Any]] = []
    overlap = 0
    for r in raw:
        tid = str(r.get("task_id", ""))
        mid = f"mbpp_{tid}"
        prompt = str(r.get("prompt", "")).strip()
        if mid in train_ids or norm_text(prompt) in train_prompts:
            overlap += 1
            continue
        code = str(r.get("code", "")).strip()
        test_list = [str(t) for t in (r.get("test_list") or [])]
        test_imports = [str(t) for t in (r.get("test_imports") or [])]
        test_code = str(r.get("test", ""))
        if not test_code.strip() and test_list:
            test_code = "\n".join(test_imports + test_list)
        elif test_imports and "import " not in test_code:
            test_code = "\n".join(test_imports) + "\n" + test_code
        rows.append({
            "id": mid,
            "task_id": tid,
            "prompt": prompt,
            "canonical_solution": code,
            "test_imports": test_imports,
            "test_list": test_list,
            "test": test_code,
        })
    rng = random.Random(2026)
    s100 = [rows[i] for i in sorted(rng.sample(range(len(rows)), min(100, len(rows))))]
    meta = {
        "full": write_jsonl(out_dir / "mbpp_plus.jsonl", rows),
        "fast": write_jsonl(out_dir / "mbpp_plus_100.jsonl", s100),
        "train_overlap_dropped": overlap,
    }
    log(f"[MBPP+] full={len(rows)} fast={len(s100)} train_overlap_dropped={overlap}")
    return rows, meta


def build_math_500(cache_dir: Path, out_dir: Path, rlvr_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_parquet_split("HuggingFaceH4/MATH-500", None, "test", cache_dir)
    train_qs: Set[str] = set()
    mp = rlvr_dir / "math_rlvr_expanded.jsonl"
    if mp.exists():
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            train_qs.add(norm_text(str(d.get("problem", "") or d.get("question", ""))))
    rows: List[Dict[str, Any]] = []
    overlap = 0
    for i, r in enumerate(raw):
        prob = str(r.get("problem", "")).strip()
        if norm_text(prob) in train_qs:
            overlap += 1
            continue
        ans = str(r.get("answer", "")).strip()
        rows.append({
            "id": str(r.get("unique_id", f"math500_{i}")).replace("/", "_"),
            "problem": prob,
            "answer": ans,
            "solution": str(r.get("solution", "")).strip(),
            "subject": str(r.get("subject", "unknown")),
            "level": int(r.get("level", 0) or 0),
        })
    s100 = stratified_sample(rows, lambda x: x["subject"], per_group=15, seed=2026)[:100]
    if len(s100) < 100:
        used = {r["id"] for r in s100}
        rng = random.Random(2026)
        rem = [r for r in rows if r["id"] not in used]
        rng.shuffle(rem)
        s100.extend(rem[: 100 - len(s100)])
    meta = {
        "full": write_jsonl(out_dir / "math_500.jsonl", rows),
        "fast": write_jsonl(out_dir / "math_500_100.jsonl", s100),
        "train_overlap_dropped": overlap,
    }
    log(f"[MATH-500] full={len(rows)} fast={len(s100)} train_overlap_dropped={overlap}")
    return rows, meta


def build_niah_2048(val_corpus: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministic 20-item passkey NIAH over held-out val_v7_balanced.txt (<=1880 est. tokens)."""
    if not val_corpus.exists():
        raise RuntimeError(f"Missing {val_corpus} for NIAH-2048 haystack")
    raw = val_corpus.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"<\|endoftext\|>", "\n", raw)
    words = raw.split()
    if len(words) < 3000:
        raise RuntimeError(f"Haystack too short ({len(words)} words) in {val_corpus}")

    lengths_tok = [512, 1024, 1536, 1850]
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    rng = random.Random(202607)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for target_tok in lengths_tok:
        n_words = max(120, int(target_tok / 1.45))
        for depth in depths:
            passkey = f"{rng.randint(100000, 999999)}"
            start = (idx * 317) % max(1, len(words) - n_words - 1)
            chunk = words[start : start + n_words]
            ins_pos = max(1, min(len(chunk) - 1, int(round(len(chunk) * depth))))
            needle = (
                f"IMPORTANT RECORD: The secret passkey for vault alpha is {passkey}. "
                f"Remember the number {passkey}."
            )
            haystack = " ".join(chunk[:ins_pos]) + " " + needle + " " + " ".join(chunk[ins_pos:])
            prompt = (
                "Read the passage carefully and find the secret 6-digit passkey.\n\n"
                f"{haystack}\n\n"
                "Question: What is the secret passkey for vault alpha?\n"
                "Answer: The secret passkey is"
            )
            rows.append({
                "id": f"niah_{target_tok}_d{int(depth * 100)}",
                "target_tokens": target_tok,
                "depth": depth,
                "est_words": len(prompt.split()),
                "est_tokens": int(round(len(prompt.split()) * 1.45)),
                "passkey": passkey,
                "prompt": prompt,
            })
            idx += 1
    meta = {
        "full": write_jsonl(out_dir / "niah_2048.jsonl", rows),
        "haystack_source": val_corpus.name,
        "lengths_tok": lengths_tok,
        "depths": depths,
    }
    log(f"[NIAH-2048] items={len(rows)} max_est_tokens={max(r['est_tokens'] for r in rows)}")
    return rows, meta


def build_niah_4096(val_corpus: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministic 20-item passkey NIAH over held-out val_v7_balanced.txt (<=4050 est. tokens)."""
    if not val_corpus.exists():
        raise RuntimeError(f"Missing {val_corpus} for NIAH-4096 haystack")
    raw = val_corpus.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"<\|endoftext\|>", "\n", raw)
    words = raw.split()
    if len(words) < 5000:
        raise RuntimeError(f"Haystack too short ({len(words)} words) in {val_corpus}")

    lengths_tok = [1024, 2048, 3072, 3850]
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    rng = random.Random(202609)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for target_tok in lengths_tok:
        n_words = max(160, int(target_tok / 1.45))
        for depth in depths:
            passkey = f"{rng.randint(100000, 999999)}"
            start = (idx * 431) % max(1, len(words) - n_words - 1)
            chunk = words[start : start + n_words]
            ins_pos = max(1, min(len(chunk) - 1, int(round(len(chunk) * depth))))
            needle = (
                f"IMPORTANT RECORD: The secret passkey for vault alpha is {passkey}. "
                f"Remember the number {passkey}."
            )
            haystack = " ".join(chunk[:ins_pos]) + " " + needle + " " + " ".join(chunk[ins_pos:])
            prompt = (
                "Read the passage carefully and find the secret 6-digit passkey.\n\n"
                f"{haystack}\n\n"
                "Question: What is the secret passkey for vault alpha?\n"
                "Answer: The secret passkey is"
            )
            rows.append({
                "id": f"niah4k_{target_tok}_d{int(depth * 100)}",
                "target_tokens": target_tok,
                "depth": depth,
                "est_words": len(prompt.split()),
                "est_tokens": int(round(len(prompt.split()) * 1.45)),
                "passkey": passkey,
                "prompt": prompt,
            })
            idx += 1
    meta = {
        "full": write_jsonl(out_dir / "niah_4096.jsonl", rows),
        "haystack_source": val_corpus.name,
        "lengths_tok": lengths_tok,
        "depths": depths,
    }
    log(f"[NIAH-4096] items={len(rows)} max_est_tokens={max(r['est_tokens'] for r in rows)}")
    return rows, meta


def audit_sft_leakage(sft_path: Path, named_sets: Dict[str, List[str]]) -> Dict[str, int]:
    """Quick exact-question substring audit against SFT v3 (sample-safe hash index)."""
    if not sft_path.exists():
        return {k: -1 for k in named_sets}
    sft_text = norm_text(sft_path.read_text(encoding="utf-8", errors="ignore"))
    hits: Dict[str, int] = {}
    for name, queries in named_sets.items():
        c = 0
        for q in queries:
            nq = norm_text(q)
            if len(nq) >= 35 and nq in sft_text:
                c += 1
        hits[name] = c
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/mnt/f/shale-data/evals/tier2")
    ap.add_argument("--cache-dir", default="/mnt/f/shale-data/evals/tier2_raw")
    ap.add_argument("--rlvr-dir", default="/mnt/f/shale-data/rlvr")
    ap.add_argument("--val-corpus", default="/mnt/f/shale-data/v7/val_v7_balanced.txt")
    ap.add_argument("--sft-v3", default="/mnt/f/shale-data/v7/sft/sft_v7_balanced_v3.txt")
    ap.add_argument("--mmlu-law-only", action="store_true", help="Only extract MMLU professional_law & jurisprudence JSONLs")
    ap.add_argument("--mmlu-med-econ-only", action="store_true", help="Only extract MMLU medicine/biomed & economics JSONLs")
    ap.add_argument("--niah-4096-only", action="store_true", help="Only build niah_4096.jsonl and update manifest_tier2.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    rlvr_dir = Path(args.rlvr_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.niah_4096_only:
        _, n4k_meta = build_niah_4096(Path(args.val_corpus), out_dir)
        mpath = out_dir / "manifest_tier2.json"
        if mpath.exists():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                manifest.setdefault("datasets", {})["niah_4096"] = n4k_meta
                mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            except Exception:
                pass
        return 0

    if args.mmlu_med_econ_only:
        me_meta = build_mmlu_med_econ_only(cache_dir, out_dir)
        mpath = out_dir / "manifest_tier2.json"
        if mpath.exists():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                manifest.setdefault("datasets", {}).setdefault("mmlu", {}).update(me_meta)
                mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            except Exception:
                pass
        return 0

    if args.mmlu_law_only:
        law_meta = build_mmlu_law_only(cache_dir, out_dir)
        mpath = out_dir / "manifest_tier2.json"
        if mpath.exists():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                manifest.setdefault("datasets", {}).setdefault("mmlu", {}).update(law_meta)
                mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            except Exception:
                pass
        return 0

    manifest: Dict[str, Any] = {
        "policy": "strictly human-authored permissive benchmarks; zero AI-generated dumps; disjoint from train/RLVR",
        "datasets": {},
    }

    arc_rows, manifest["datasets"]["arc_challenge"] = build_arc_challenge(cache_dir, out_dir)
    mmlu_rows, manifest["datasets"]["mmlu"] = build_mmlu(cache_dir, out_dir)
    ifeval_rows, manifest["datasets"]["ifeval"] = build_ifeval(cache_dir, out_dir)
    he_rows, manifest["datasets"]["humaneval_plus"] = build_humaneval_plus(cache_dir, out_dir)
    mbpp_rows, manifest["datasets"]["mbpp_plus"] = build_mbpp_plus(cache_dir, out_dir, rlvr_dir)
    math_rows, manifest["datasets"]["math_500"] = build_math_500(cache_dir, out_dir, rlvr_dir)
    _, manifest["datasets"]["niah_2048"] = build_niah_2048(Path(args.val_corpus), out_dir)
    _, manifest["datasets"]["niah_4096"] = build_niah_4096(Path(args.val_corpus), out_dir)

    manifest["sft_v3_exact_hits"] = audit_sft_leakage(
        Path(args.sft_v3),
        {
            "arc_challenge": [r["question"] for r in arc_rows],
            "mmlu": [r["question"] for r in mmlu_rows[:500]],
            "ifeval": [r["prompt"] for r in ifeval_rows],
            "humaneval_plus": [r["prompt"].splitlines()[0] for r in he_rows if r["prompt"].splitlines()],
            "mbpp_plus": [r["prompt"] for r in mbpp_rows],
            "math_500": [r["problem"] for r in math_rows],
        },
    )
    log(f"[LEAK-AUDIT] SFT v3 exact substring hits: {manifest['sft_v3_exact_hits']}")

    mpath = out_dir / "manifest_tier2.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Wrote {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
