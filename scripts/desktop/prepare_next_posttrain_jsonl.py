#!/usr/bin/env python3
"""Build next-generation post-training datasets incorporating Wave 15 eval learnings.

Outputs (leaves active Wave 15 v8/v6/rlvr files untouched):
  - /mnt/f/shale-data/v7/sft/sft_v7_balanced_v9.jsonl
  - /mnt/f/shale-data/v7/orpo_v7_v7.jsonl
  - /mnt/f/shale-data/rlvr/rag_abstain_rlvr_v2.jsonl
  - /mnt/f/shale-data/v7/posttrain_v9_manifest.json
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.grounded_chat_slices import (  # noqa: E402
    AI_BOILERPLATE_RE,
    build_brevity_format_sft,
    build_clean_pretrain_replay,
    build_false_premise_refusal_reject_orpo,
    build_nocontext_abstention_and_trivia,
    build_rag_multiturn_dialogues,
    fetch_coqa_train_multiturn,
    scrub_ai_boilerplate,
)
from _desktop_lib.grounded_qa_slices import (  # noqa: E402
    build_abstain_rlvr_rows,
    has_forum_meta_chatter,
    is_truncated_opener,
)
from _desktop_lib.raft_builders import (  # noqa: E402
    load_base_rc_pairs,
    load_entity_passages,
)
from prepare_posttrain_jsonl import (  # noqa: E402
    DATA_DIR,
    SFT_DIR,
    V7_DIR,
    WIKI_RAG,
    RETRO_RAG,
    load_leak_index,
    make_leak_checker,
    sha256_file,
    write_jsonl_atomic,
)

IN_SFT_V8 = SFT_DIR / "sft_v7_balanced_v8.jsonl"
IN_ORPO_V6 = V7_DIR / "orpo_v7_v6.jsonl"
DOMAINS_DIR = V7_DIR / "domains"
COQA_CACHE = V7_DIR / "raw_addon" / "coqa_train_cache.jsonl"

OUT_SFT_V9 = SFT_DIR / "sft_v7_balanced_v9.jsonl"
OUT_ORPO_V7 = V7_DIR / "orpo_v7_v7.jsonl"
OUT_RLVR_V2 = DATA_DIR / "rlvr" / "rag_abstain_rlvr_v2.jsonl"
OUT_MANIFEST = V7_DIR / "posttrain_v9_manifest.json"

_CALC_TAG_RE = re.compile(r"<<[0-9+\-*/().\s=]+>>")
_HARD_REFUSAL_RE = re.compile(
    r"(?:provided context does not|not enough information|cannot answer|"
    r"does not (?:mention|provide|contain|state)|not mentioned in the|"
    r"insufficient (?:information|context))",
    re.IGNORECASE,
)


def _is_hard_ctx_refusal(prompt: str, chosen: str) -> bool:
    if "Context:" not in prompt or "Question:" not in prompt:
        return False
    if "Instead, it states:" in chosen or chosen.lstrip().startswith("Actually,"):
        return False
    return bool(_HARD_REFUSAL_RE.search(chosen))


def main() -> int:
    t0 = time.time()
    rng = random.Random(20261601)
    exact, shingles = load_leak_index()
    is_leaking = make_leak_checker(exact, shingles)
    print(f"[LEAK-INDEX] exact={len(exact):,} shingles={len(shingles):,}", flush=True)

    entity_docs = load_entity_passages(WIKI_RAG, RETRO_RAG, max_wiki=16000, seed=20261602)
    rc_pairs = load_base_rc_pairs(SFT_DIR / "sft_v7_balanced_v7.jsonl")
    print(f"[SOURCES] entity_docs={len(entity_docs):,} rc_pairs={len(rc_pairs):,}", flush=True)

    # --- 1. Load & scrub SFT v8 ---
    sft_rows: List[Dict[str, str]] = []
    fp_sft_rows: List[Dict[str, str]] = []
    stats_sft: Counter = Counter()
    with IN_SFT_V8.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            resp, dropped = scrub_ai_boilerplate(str(r.get("response", "")))
            if dropped:
                stats_sft["dropped_ai_bp"] += 1
                continue
            if resp != r.get("response", ""):
                stats_sft["stripped_ai_bp"] += 1
                r["response"] = resp
            if r.get("domain") == "raft_false_premise":
                fp_sft_rows.append(r)
            sft_rows.append(r)

    # --- 2. Build new SFT slices ---
    coqa_mt = fetch_coqa_train_multiturn(COQA_CACHE, rng, target=3000, is_leaking=is_leaking, max_convs=1400)
    rag_mt = build_rag_multiturn_dialogues(entity_docs, rng, target=1500, is_leaking=is_leaking)
    abs_sft, trivia_sft, abs_orpo = build_nocontext_abstention_and_trivia(
        entity_docs, rng, n_abstain=400, n_trivia=250, n_orpo=200, is_leaking=is_leaking
    )
    fmt_sft = build_brevity_format_sft(entity_docs, rng, target=350, is_leaking=is_leaking)
    replay_sft = build_clean_pretrain_replay(
        DOMAINS_DIR, rng, target=3500, is_leaking=is_leaking, forum_check=has_forum_meta_chatter
    )
    print(
        f"[NEW-SFT] coqa_mt={len(coqa_mt):,} rag_mt={len(rag_mt):,} "
        f"nocontext_abs={len(abs_sft)} trivia={len(trivia_sft)} format={len(fmt_sft)} replay={len(replay_sft):,}",
        flush=True,
    )

    sft_rows.extend(coqa_mt)
    sft_rows.extend(rag_mt)
    sft_rows.extend(abs_sft)
    sft_rows.extend(trivia_sft)
    sft_rows.extend(fmt_sft)
    sft_rows.extend(replay_sft)
    clean_sft: List[Dict[str, str]] = []
    for r in sft_rows:
        p = str(r.get("prompt", ""))
        resp = str(r.get("response", ""))
        if _CALC_TAG_RE.search(p) or _CALC_TAG_RE.search(resp):
            stats_sft["dropped_calc_tag"] += 1
            continue
        if is_truncated_opener(p, resp):
            stats_sft["dropped_trunc_opener"] += 1
            continue
        clean_sft.append(r)
    sft_rows = clean_sft
    rng.shuffle(sft_rows)
    write_jsonl_atomic(OUT_SFT_V9, sft_rows)

    # --- 3. Build ORPO v7 (0 hard Context: refusals!) ---
    orpo_rows: List[Dict[str, str]] = []
    stats_orpo: Counter = Counter()
    anti_bp_orpo: List[Dict[str, str]] = []
    with IN_ORPO_V6.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            p = str(r.get("prompt", ""))
            w = str(r.get("chosen", ""))
            l = str(r.get("rejected", ""))
            if _is_hard_ctx_refusal(p, w):
                stats_orpo["dropped_ctx_hard_refusal"] += 1
                continue
            w_clean, dropped = scrub_ai_boilerplate(w)
            if dropped:
                stats_orpo["dropped_ai_bp"] += 1
                continue
            if w_clean != w:
                stats_orpo["stripped_ai_bp"] += 1
                if len(anti_bp_orpo) < 100 and not AI_BOILERPLATE_RE.search(w_clean):
                    anti_bp_orpo.append({"prompt": p, "chosen": w_clean, "rejected": w, "domain": "anti_ai_bp_orpo"})
                r["chosen"] = w_clean
            orpo_rows.append(r)

    fp_orpo = build_false_premise_refusal_reject_orpo(fp_sft_rows, rng, target=150)
    orpo_rows.extend(abs_orpo)
    orpo_rows.extend(fp_orpo)
    orpo_rows.extend(anti_bp_orpo)
    rng.shuffle(orpo_rows)

    rem_ctx_ref = sum(
        1 for r in orpo_rows
        if _is_hard_ctx_refusal(r.get("prompt", ""), r.get("chosen", ""))
    )
    assert rem_ctx_ref == 0, f"Expected 0 hard Context: refusals in ORPO v7, found {rem_ctx_ref}"
    write_jsonl_atomic(OUT_ORPO_V7, orpo_rows)
    print(
        f"[NEW-ORPO] total={len(orpo_rows):,} dropped_ctx_ref={stats_orpo['dropped_ctx_hard_refusal']} "
        f"added_nocontext={len(abs_orpo)} fp_no_refuse={len(fp_orpo)} anti_bp={len(anti_bp_orpo)} rem_ctx_ref={rem_ctx_ref}",
        flush=True,
    )

    # --- 4. Build rebalanced Abstain-R1 RLVR v2 (90% ans / 10% unans) ---
    rlvr_raw = build_abstain_rlvr_rows(rc_pairs, entity_docs, is_leaking, rng, total_target=1800)
    ans_pool = [x for x in rlvr_raw if x.get("answerable")]
    abs_pool = [x for x in rlvr_raw if not x.get("answerable")]
    rng.shuffle(ans_pool)
    rng.shuffle(abs_pool)
    rlvr_v2 = ans_pool[:1350] + abs_pool[:150]
    rng.shuffle(rlvr_v2)
    write_jsonl_atomic(OUT_RLVR_V2, rlvr_v2)
    n_ans_v2 = sum(1 for x in rlvr_v2 if x.get("answerable"))
    n_abs_v2 = len(rlvr_v2) - n_ans_v2
    print(f"[NEW-RLVR] total={len(rlvr_v2):,} ans={n_ans_v2} ({100.0*n_ans_v2/max(1,len(rlvr_v2)):.1f}%) unans={n_abs_v2}", flush=True)

    dom_counts = Counter(r.get("domain", "other") for r in sft_rows)
    manifest = {
        "created_elapsed_sec": round(time.time() - t0, 2),
        "leak_index": {"exact": len(exact), "shingles": len(shingles)},
        "sft_v9": {
            "path": str(OUT_SFT_V9),
            "rows": len(sft_rows),
            "bytes": OUT_SFT_V9.stat().st_size,
            "sha256": sha256_file(OUT_SFT_V9),
            "scrub_stats": dict(stats_sft),
            "domains": dict(dom_counts.most_common()),
        },
        "orpo_v7": {
            "path": str(OUT_ORPO_V7),
            "pairs": len(orpo_rows),
            "bytes": OUT_ORPO_V7.stat().st_size,
            "sha256": sha256_file(OUT_ORPO_V7),
            "hard_ctx_refusals_remaining": rem_ctx_ref,
            "scrub_stats": dict(stats_orpo),
        },
        "rag_abstain_rlvr_v2": {
            "path": str(OUT_RLVR_V2),
            "items": len(rlvr_v2),
            "answerable": n_ans_v2,
            "unanswerable": n_abs_v2,
            "bytes": OUT_RLVR_V2.stat().st_size,
            "sha256": sha256_file(OUT_RLVR_V2),
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {OUT_MANIFEST} ({manifest['created_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
