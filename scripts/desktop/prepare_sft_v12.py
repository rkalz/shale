#!/usr/bin/env python3
"""Build Wave 18 sft_v7_balanced_v12.jsonl from sft_v7_balanced_v11.jsonl.

Appends casual multi-turn anti-echo/perspective-tracking dialogues, expanded
Shale identity multi-turn follow-ups, and playful/creative engagement pairs
(100% programmatic, zero external LLM, zero eval collisions).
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
from typing import Any, Dict, List

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.chat_dialogue_v12 import (  # noqa: E402
    build_casual_multiturn_anti_echo_pairs,
    build_creative_vs_canned_refusal_orpo,
    build_identity_followup_pairs,
    build_open_context_summary_pairs,
)
from _desktop_lib.chat_think_v12 import build_general_think_pairs  # noqa: E402

DEFAULT_IN = "/mnt/f/shale-data/v7/sft/sft_v7_balanced_v11.jsonl"
DEFAULT_THINK_IN = "/mnt/f/shale-data/v7/sft/sft_think_v5.jsonl"
DEFAULT_HYBRID_IN = "/mnt/f/shale-data/v7/sft/sft_hybrid_think_v4.jsonl"
DEFAULT_RAG_WIKI = "/mnt/f/shale-data/rag_wiki_2026.txt"
DEFAULT_OUT = "/mnt/f/shale-data/v7/sft/sft_v7_balanced_v12.jsonl"
DEFAULT_THINK_OUT = "/mnt/f/shale-data/v7/sft/sft_think_v6.jsonl"
DEFAULT_HYBRID_OUT = "/mnt/f/shale-data/v7/sft/sft_hybrid_think_v5.jsonl"
DEFAULT_MANIFEST = "/mnt/f/shale-data/v7/sft/sft_v7_balanced_v12_manifest.json"
_PERSONA_LEAK_RE = re.compile(
    r"\b(?:professional writer|blogger|former colleague|speaker for various|podcast|"
    r"i(?:'m| am) a (?:beginner|student|developer|software engineer|programmer|freelancer|teacher|hobbyist)(?:\s+in)?|"
    r"i(?:'ve| have) been (?:learning|studying|working (?:on|with|as))\b[^.\n]{0,40}\bfor\b|"
    r"my day job)\b",
    re.IGNORECASE,
)
_HTML_ASK_RE = re.compile(r"\b(?:html|css|dom|webpage|markup|href|div|navbar|tag)\b", re.IGNORECASE)
_HTML_TAG_BLEED_RE = re.compile(r"<(?:div|span|ul|li|a\s+href|section)\b", re.IGNORECASE)
_MALFORMED_THINK_RE = re.compile(r"</?thought>", re.IGNORECASE)
_FENCED_RE = re.compile(r"```[\s\S]*?```")


def _is_trunc_opener(resp: str) -> bool:
    t = (resp or "").strip()
    if not t or "\n" in t or len(t) > 140 or "```" in t or "####" in t or "{" in t:
        return False
    return (t.endswith(":") and len(t.split()) <= 24) or (t.endswith(",") and len(t.split()) <= 4)


def _scrub_sft_rows(rows: List[Dict[str, Any]]) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    kept: List[Dict[str, Any]] = []
    drops = {"persona": 0, "trunc": 0, "html": 0, "bad_think": 0}
    for r in rows:
        p = str(r.get("prompt", ""))
        resp = str(r.get("response", r.get("completion", r.get("output", ""))))
        if _PERSONA_LEAK_RE.search(resp):
            drops["persona"] += 1
            continue
        if _is_trunc_opener(resp):
            drops["trunc"] += 1
            continue
        if not _HTML_ASK_RE.search(p) and _HTML_TAG_BLEED_RE.search(_FENCED_RE.sub("", resp)):
            drops["html"] += 1
            continue
        if _MALFORMED_THINK_RE.search(resp):
            drops["bad_think"] += 1
            continue
        kept.append(r)
    return kept, drops


def _refresh_aux_think(
    in_path: Path, out_path: Path, extra_rows: List[Dict[str, str]],
    seed: int, is_leaking, write_jsonl_atomic,
) -> Dict[str, Any]:
    raw_rows = [json.loads(ln) for ln in in_path.open("r", encoding="utf-8") if ln.strip()]
    clean_rows, drops = _scrub_sft_rows(raw_rows)
    merged = clean_rows + extra_rows
    random.Random(seed).shuffle(merged)
    cols = sum(1 for r in extra_rows if is_leaking(f"{r['prompt']}\n{r['response']}"))
    if cols != 0:
        raise RuntimeError(f"Refusing to write {out_path.name} with {cols} eval collisions")
    write_jsonl_atomic(out_path, merged)
    print(f"[SFT-AUX] {out_path.name}: {len(raw_rows)}-{sum(drops.values())}({drops}) + {len(extra_rows)} -> {len(merged)} rows", flush=True)
    return {"in": len(raw_rows), "drops": drops, "added": len(extra_rows), "out": len(merged)}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build sft_v7_balanced_v12.jsonl (+ sft_think_v6 / sft_hybrid_think_v5)")
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN)
    ap.add_argument("--think-in", default=DEFAULT_THINK_IN)
    ap.add_argument("--hybrid-in", default=DEFAULT_HYBRID_IN)
    ap.add_argument("--rag-wiki", default=DEFAULT_RAG_WIKI)
    ap.add_argument("--out", dest="out_path", default=DEFAULT_OUT)
    ap.add_argument("--think-out", default=DEFAULT_THINK_OUT)
    ap.add_argument("--hybrid-out", default=DEFAULT_HYBRID_OUT)
    ap.add_argument("--manifest", dest="manifest_path", default=DEFAULT_MANIFEST)
    ap.add_argument("--n-casual", type=int, default=160)
    ap.add_argument("--n-identity", type=int, default=60)
    ap.add_argument("--n-creative", type=int, default=100)
    ap.add_argument("--n-open-summary", type=int, default=200)
    ap.add_argument("--n-general-think", type=int, default=180)
    ap.add_argument("--seed", type=int, default=20261812)
    args = ap.parse_args(argv)

    t0 = time.time()
    from prepare_posttrain_jsonl import load_leak_index, make_leak_checker, sha256_file, write_jsonl_atomic

    exact, shingles = load_leak_index()
    is_leaking = make_leak_checker(exact, shingles)

    base_rows: List[Dict[str, Any]] = []
    with Path(args.in_path).open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                base_rows.append(json.loads(ln))
    in_count = len(base_rows)
    base_rows, drops = _scrub_sft_rows(base_rows)

    casual_sft, _ = build_casual_multiturn_anti_echo_pairs(target=args.n_casual, seed=args.seed, is_leaking=is_leaking)
    id_sft, _ = build_identity_followup_pairs(target_sft=args.n_identity, target_orpo=0, seed=args.seed + 1, is_leaking=is_leaking)
    creative_sft, _ = build_creative_vs_canned_refusal_orpo(target=args.n_creative, seed=args.seed + 2, is_leaking=is_leaking)
    open_sum_sft, _ = build_open_context_summary_pairs(Path(args.rag_wiki), target=args.n_open_summary, seed=args.seed + 3, is_leaking=is_leaking)
    gen_think_sft, _ = build_general_think_pairs(target_sft=max(250, args.n_general_think), target_orpo=0, seed=args.seed + 4, is_leaking=is_leaking)

    added = casual_sft + id_sft + creative_sft + open_sum_sft + gen_think_sft[: args.n_general_think]
    eval_collisions = sum(1 for r in added if is_leaking(f"{r['prompt']}\n{r['response']}"))
    if eval_collisions != 0:
        raise RuntimeError(f"Refusing to write sft_v7_balanced_v12.jsonl with {eval_collisions} eval collisions")

    merged = base_rows + added
    rng = random.Random(args.seed + 99)
    rng.shuffle(merged)

    out_p = Path(args.out_path)
    write_jsonl_atomic(out_p, merged)
    aux_stats: Dict[str, Any] = {}
    if Path(args.think_in).exists():
        aux_stats["think_v6"] = _refresh_aux_think(
            Path(args.think_in), Path(args.think_out), gen_think_sft[:250], args.seed + 101, is_leaking, write_jsonl_atomic
        )
    if Path(args.hybrid_in).exists():
        aux_stats["hybrid_v5"] = _refresh_aux_think(
            Path(args.hybrid_in), Path(args.hybrid_out), gen_think_sft[:180], args.seed + 102, is_leaking, write_jsonl_atomic
        )
    by_dom = Counter(str(r.get("domain", "")) for r in added)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_path": args.in_path,
        "input_rows": in_count,
        "drops": drops,
        "added_rows": len(added),
        "added_by_domain": dict(by_dom),
        "aux_refreshed": aux_stats,
        "output_path": args.out_path,
        "output_rows": len(merged),
        "eval_collisions": eval_collisions,
        "output_sha256": sha256_file(out_p),
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[SFT-V12] {in_count}-{sum(drops.values())}({drops}) + {len(added)} ({dict(by_dom)}) -> {len(merged)} rows | collisions={eval_collisions} | {manifest['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
