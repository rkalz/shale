#!/usr/bin/env python3
"""Purify Wave 16 ORPO dataset into Wave 17 orpo_v7_v8.jsonl.

Fixes two root causes observed in Wave 16 branch_chat ORPO:
  1. Drops synthetic Context+Question rows whose chosen answer is a hard refusal
     (leaving false-premise "Actually, ... Instead, it states:" corrections and
     non-Context NLI/toxicity rows intact).
  2. Diversifies a subset of rejected refusal phrasings on answerable-context rows
     to include the exact paraphrase templates the model drifted toward in Wave 16.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

BROAD_CTX_REFUSAL_RE = re.compile(
    r"(provided context does not|not enough information|cannot answer|"
    r"does not mention|not mentioned in the|context doesn'?t contain|"
    r"not in the provided context|cannot determine|not stated there|"
    r"no information in the|does not state|does not contain|"
    r"does not specify|no mention of)",
    re.IGNORECASE,
)

DIVERSIFIED_REJECT_TEMPLATES = (
    "That information is not in the provided context.",
    "I cannot determine that from the given passage because it is not stated there.",
    "I cannot determine that from the given context because it is not stated there.",
)

DEFAULT_IN = "/mnt/f/shale-data/v7/orpo_v7_v7.jsonl"
DEFAULT_OUT = "/mnt/f/shale-data/v7/orpo_v7_v8.jsonl"
DEFAULT_MANIFEST = "/mnt/f/shale-data/v7/orpo_v7_v8_manifest.json"


def has_ctx_qa(prompt: str) -> bool:
    return ("Context:" in prompt) and ("Question:" in prompt)


def is_poisoned_ctx_chosen(prompt: str, chosen: str) -> bool:
    if not has_ctx_qa(prompt):
        return False
    lead = chosen.lstrip()
    if "Instead, it states:" in chosen or lead.startswith("Actually,"):
        return False
    if lead.startswith("According to the provided context"):
        return False
    return bool(BROAD_CTX_REFUSAL_RE.search(chosen))


def purify_rows(
    rows: List[Dict[str, Any]],
    seed: int = 20261701,
    diversify_n: int = 300,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    dropped_reasons: Counter = Counter()
    for row in rows:
        prompt = str(row.get("prompt", ""))
        chosen = str(row.get("chosen", ""))
        if is_poisoned_ctx_chosen(prompt, chosen):
            dropped_reasons[chosen.strip()[:60]] += 1
            continue
        kept.append(dict(row))

    cand_idxs = [
        i
        for i, row in enumerate(kept)
        if has_ctx_qa(str(row.get("prompt", "")))
        and BROAD_CTX_REFUSAL_RE.search(str(row.get("rejected", "")))
    ]
    rng = random.Random(seed)
    rng.shuffle(cand_idxs)
    n_div = min(max(0, diversify_n), len(cand_idxs))
    div_counts: Counter = Counter()
    for k in range(n_div):
        tmpl = DIVERSIFIED_REJECT_TEMPLATES[k % len(DIVERSIFIED_REJECT_TEMPLATES)]
        kept[cand_idxs[k]]["rejected"] = tmpl
        div_counts[tmpl] += 1

    remaining_poisoned = sum(
        1
        for r in kept
        if is_poisoned_ctx_chosen(str(r.get("prompt", "")), str(r.get("chosen", "")))
    )
    stats: Dict[str, Any] = {
        "input_rows": len(rows),
        "output_rows": len(kept),
        "dropped_poisoned_chosen": sum(dropped_reasons.values()),
        "dropped_top_prefixes": dict(dropped_reasons.most_common(10)),
        "remaining_poisoned_chosen": remaining_poisoned,
        "ctx_rejected_refusal_pool": len(cand_idxs),
        "diversified_rejected": n_div,
        "diversified_counts": dict(div_counts),
        "seed": seed,
    }
    return kept, stats


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Purify orpo_v7_v7.jsonl -> orpo_v7_v8.jsonl")
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN)
    ap.add_argument("--out", dest="out_path", default=DEFAULT_OUT)
    ap.add_argument("--manifest", dest="manifest_path", default=DEFAULT_MANIFEST)
    ap.add_argument("--seed", type=int, default=20261701)
    ap.add_argument("--diversify-n", type=int, default=300)
    ap.add_argument("--skip-leak-check", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    in_p = Path(args.in_path)
    out_p = Path(args.out_path)
    man_p = Path(args.manifest_path)

    rows: List[Dict[str, Any]] = []
    with in_p.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    purified, stats = purify_rows(rows, seed=args.seed, diversify_n=args.diversify_n)

    eval_collisions = 0
    if not args.skip_leak_check:
        from prepare_posttrain_jsonl import load_leak_index, make_leak_checker, sha256_file, write_jsonl_atomic

        exact, shingles = load_leak_index()
        is_leaking = make_leak_checker(exact, shingles)
        clean: List[Dict[str, Any]] = []
        dropped_leaks = 0
        for r in purified:
            if is_leaking(f"{r.get('prompt', '')}\n{r.get('chosen', '')}"):
                dropped_leaks += 1
                continue
            clean.append(r)
        purified = clean
        stats["output_rows"] = len(purified)
        stats["dropped_eval_collisions"] = dropped_leaks
        stats["eval_collisions"] = sum(
            1 for r in purified if is_leaking(f"{r.get('prompt', '')}\n{r.get('chosen', '')}")
        )
        if stats["eval_collisions"] != 0:
            raise RuntimeError(f"Refusing to write output with {stats['eval_collisions']} eval collisions")
        write_jsonl_atomic(out_p, purified)
        stats["input_sha256"] = sha256_file(in_p)
        stats["output_sha256"] = sha256_file(out_p)
    else:
        stats["eval_collisions"] = None
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with tmp_p.open("w", encoding="utf-8") as f:
            for r in purified:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp_p.replace(out_p)

    stats["input_path"] = str(in_p)
    stats["output_path"] = str(out_p)
    stats["elapsed_sec"] = round(time.time() - t0, 2)
    man_p.parent.mkdir(parents=True, exist_ok=True)
    man_p.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(
        f"[ORPO-V8] in={stats['input_rows']} out={stats['output_rows']} "
        f"dropped={stats['dropped_poisoned_chosen']} remaining_poisoned={stats['remaining_poisoned_chosen']} "
        f"diversified={stats['diversified_rejected']} eval_collisions={stats['eval_collisions']} "
        f"elapsed={stats['elapsed_sec']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
