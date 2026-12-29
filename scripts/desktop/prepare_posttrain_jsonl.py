#!/usr/bin/env python3
"""Build Wave 15 JSONL post-training datasets and Abstain-R1 RLVR pool.

Outputs:
  - /mnt/f/shale-data/v7/sft/sft_v7_balanced_v8.jsonl
  - /mnt/f/shale-data/v7/orpo_v7_v6.jsonl
  - /mnt/f/shale-data/v7/sft/sft_hybrid_think_v3.jsonl
  - /mnt/f/shale-data/rlvr/rag_abstain_rlvr.jsonl
  - /mnt/f/shale-data/v7/posttrain_v8_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.chat_quality_slices import (  # noqa: E402
    build_calibration_sft,
    build_identity_orpo,
    build_identity_sft,
    build_multiturn_sft,
    build_think_orpo_pairs,
    is_leaking_persona,
    strip_unrequested_confidence,
)
from _desktop_lib.grounded_qa_slices import (  # noqa: E402
    build_abstain_rlvr_rows,
    build_false_premise_qa,
    build_raft_think_rows,
    build_yesno_grounded_qa,
    has_forum_meta_chatter,
    has_unprompted_mc_leak,
    is_truncated_opener,
    strip_forum_meta_chatter,
    strip_unrequested_urls,
)
from _desktop_lib.raft_builders import (  # noqa: E402
    build_raft_orpo_pairs,
    build_raft_sft_rows,
    load_base_rc_pairs,
    load_entity_passages,
)

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
SFT_DIR = V7_DIR / "sft"
EVALS_DIR = DATA_DIR / "evals"
VAL_PATH = V7_DIR / "val_v7_balanced.txt"

IN_SFT_V7 = SFT_DIR / "sft_v7_balanced_v7.jsonl"
IN_ORPO_V5 = V7_DIR / "orpo_v7_v5.jsonl"
IN_THINK_V2 = SFT_DIR / "sft_think_v2.txt"
WIKI_RAG = DATA_DIR / "rag_wiki_2026.txt"
RETRO_RAG = DATA_DIR / "rag_retro_sdks.txt"

OUT_SFT_V8 = SFT_DIR / "sft_v7_balanced_v8.jsonl"
OUT_ORPO_V6 = V7_DIR / "orpo_v7_v6.jsonl"
OUT_HYBRID_V3 = SFT_DIR / "sft_hybrid_think_v3.jsonl"
OUT_ABSTAIN_RLVR = DATA_DIR / "rlvr" / "rag_abstain_rlvr.jsonl"
OUT_MANIFEST = V7_DIR / "posttrain_v8_manifest.json"

WORD_RE = re.compile(r"[a-z0-9]+")
REFUSAL_RE = re.compile(
    r"(?:not in the provided context|cannot answer|insufficient information|"
    r"does not (?:mention|provide|contain|state)|not enough information)",
    re.IGNORECASE,
)


def norm_text(s: str) -> str:
    return " ".join(WORD_RE.findall((s or "").lower()))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def load_leak_index() -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    exact: Set[str] = set()
    shingles: Set[Tuple[str, ...]] = set()

    def add_text(t: str) -> None:
        nt = norm_text(t)
        if len(nt) >= 16:
            exact.add(nt)
        ws = nt.split()
        if len(ws) >= 16:
            for i in range(0, len(ws) - 15, 4):
                shingles.add(tuple(ws[i : i + 16]))

    if VAL_PATH.exists():
        add_text(VAL_PATH.read_text(encoding="utf-8", errors="ignore"))
    if EVALS_DIR.exists():
        for jp in sorted(EVALS_DIR.rglob("*.jsonl")):
            with jp.open("r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    ls = ln.strip()
                    if not ls:
                        continue
                    try:
                        row = json.loads(ls)
                    except json.JSONDecodeError:
                        continue
                    for k in ("prompt", "question", "question_stem", "ctx", "goal", "problem", "needle", "context", "story"):
                        v = row.get(k)
                        if isinstance(v, str) and v.strip():
                            add_text(v)
                    turns = row.get("turns")
                    if isinstance(turns, list):
                        for t in turns:
                            if isinstance(t, dict) and isinstance(t.get("question"), str):
                                add_text(t["question"])
    return exact, shingles


def make_leak_checker(exact: Set[str], shingles: Set[Tuple[str, ...]]):
    def is_leaking(text: str) -> bool:
        nt = norm_text(text)
        if not nt:
            return False
        if nt in exact:
            return True
        ws = nt.split()
        if len(ws) >= 16:
            for i in range(0, len(ws) - 15, 4):
                if tuple(ws[i : i + 16]) in shingles:
                    return True
        return False
    return is_leaking


def write_jsonl_atomic(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def has_unclosed_think(text: str) -> bool:
    t = text or ""
    return t.count("<think>") != t.count("</think>")


def load_think_blocks(path: Path) -> List[str]:
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    return [b.strip() for b in raw.split("\n\n") if b.strip() and "\nAssistant:" in b]


def main() -> int:
    t0 = time.time()
    rng = random.Random(20261508)
    exact, shingles = load_leak_index()
    is_leaking = make_leak_checker(exact, shingles)
    print(f"[LEAK-INDEX] exact={len(exact):,} shingles={len(shingles):,}")

    entity_docs = load_entity_passages(WIKI_RAG, RETRO_RAG, max_wiki=14000, seed=20261502)
    rc_pairs = load_base_rc_pairs(IN_SFT_V7)
    print(f"[SOURCES] entity_docs={len(entity_docs):,} rc_pairs={len(rc_pairs):,}")

    # --- 1. Build SFT v8 JSONL ---
    sft_rows: List[Dict[str, str]] = []
    stats_sft: Counter = Counter()
    with IN_SFT_V7.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            dom = str(r.get("domain", "other"))
            if dom in ("rc_ans", "rc_abs"):
                stats_sft["dropped_old_rc"] += 1
                continue
            p = str(r.get("prompt", ""))
            resp = str(r.get("response", ""))
            if not p.strip() or not resp.strip():
                continue
            if is_leaking_persona(p, resp):
                stats_sft["dropped_bad_persona"] += 1
                continue
            if is_leaking(p):
                stats_sft["dropped_base_leak"] += 1
                continue
            resp, conf_stripped = strip_unrequested_confidence(p, resp)
            if conf_stripped:
                stats_sft["conf_stripped"] += 1
            resp, meta_changed = strip_forum_meta_chatter(resp)
            if meta_changed:
                stats_sft["forum_meta_stripped"] += 1
            resp, url_changed = strip_unrequested_urls(p, resp, domain=dom)
            if url_changed:
                stats_sft["stray_url_stripped"] += 1
            if not resp.strip() or has_forum_meta_chatter(resp) or has_forum_meta_chatter(p):
                stats_sft["dropped_forum_meta"] += 1
                continue
            if is_truncated_opener(p, resp, domain=dom):
                stats_sft["dropped_trunc_opener"] += 1
                continue
            if has_unprompted_mc_leak(p, resp):
                stats_sft["dropped_mc_leak"] += 1
                continue
            if has_unclosed_think(resp):
                stats_sft["dropped_unclosed_think"] += 1
                continue
            if not p.endswith("\nAssistant: "):
                if p.endswith("\nAssistant:"):
                    p = p + " "
                else:
                    p = p.rstrip() + "\nAssistant: "
            sft_rows.append({"prompt": p, "response": resp, "domain": dom})

    raft_sft = build_raft_sft_rows(rc_pairs, entity_docs, is_leaking, rng, total_target=5000)
    yesno_sft, yesno_orpo = build_yesno_grounded_qa(entity_docs, rc_pairs, is_leaking, rng, sft_target=500, orpo_target=150)
    fp_sft, fp_orpo = build_false_premise_qa(entity_docs, rc_pairs, is_leaking, rng, sft_target=450, orpo_target=150)
    mt_sft = build_multiturn_sft(rng, entity_docs=entity_docs, is_leaking=is_leaking)
    id_sft = build_identity_sft(rng, target=80)
    cal_sft = build_calibration_sft(rng, entity_docs=entity_docs, is_leaking=is_leaking, target=60)

    new_sft_slices = [
        r for r in (raft_sft + yesno_sft + fp_sft + mt_sft + id_sft + cal_sft)
        if not is_truncated_opener(r["prompt"], r["response"], domain=r["domain"])
    ]
    for r in new_sft_slices:
        assert not is_leaking(r["prompt"]), f"Leak in new SFT row: {r['prompt'][:120]!r}"
        assert not has_unclosed_think(r["response"]), "Unclosed think in new SFT"
        assert not has_forum_meta_chatter(r["response"]), "Forum meta in new SFT"

    sft_rows.extend(new_sft_slices)
    rng.shuffle(sft_rows)
    write_jsonl_atomic(OUT_SFT_V8, sft_rows)
    sft_dom_counts = dict(Counter(r["domain"] for r in sft_rows).most_common())
    print(f"[SFT-V8] total={len(sft_rows):,} stats={dict(stats_sft)} domains={sft_dom_counts}")

    # --- 2. Build ORPO v6 JSONL ---
    orpo_rows: List[Dict[str, str]] = []
    stats_orpo: Counter = Counter()
    ctx_ref_kept = 0
    with IN_ORPO_V5.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            p = str(r.get("prompt", ""))
            ch = str(r.get("chosen", ""))
            rj = str(r.get("rejected", ""))
            if not p.strip() or not ch.strip() or not rj.strip():
                continue
            ch, ch_cs = strip_unrequested_confidence(p, ch)
            rj, rj_cs = strip_unrequested_confidence(p, rj)
            if ch_cs or rj_cs:
                stats_orpo["conf_stripped"] += 1
            ch, ch_mc = strip_forum_meta_chatter(ch)
            if ch_mc:
                stats_orpo["forum_meta_stripped"] += 1
            ch, ch_uc = strip_unrequested_urls(p, ch, domain="orpo")
            if ch_uc:
                stats_orpo["stray_url_stripped"] += 1
            if not ch.strip() or has_forum_meta_chatter(ch) or has_forum_meta_chatter(p):
                stats_orpo["dropped_forum_meta"] += 1
                continue
            if is_truncated_opener(p, ch, domain="orpo"):
                stats_orpo["dropped_trunc_opener"] += 1
                continue
            if has_unprompted_mc_leak(p, ch):
                stats_orpo["dropped_mc_leak"] += 1
                continue
            if is_leaking_persona(p, ch):
                stats_orpo["dropped_bad_persona"] += 1
                continue
            if is_leaking(p):
                stats_orpo["dropped_base_leak"] += 1
                continue
            if "Context:" in p and REFUSAL_RE.search(ch):
                if ctx_ref_kept >= 200:
                    stats_orpo["dropped_excess_refusal"] += 1
                    continue
                ctx_ref_kept += 1
            if not rj.strip():
                continue
            orpo_rows.append({"prompt": p, "chosen": ch, "rejected": rj})

    think_blocks = load_think_blocks(IN_THINK_V2)
    raft_orpo = build_raft_orpo_pairs(raft_sft, entity_docs, rng, target=800)
    think_orpo = build_think_orpo_pairs(think_blocks, rng, target=400)
    id_orpo = build_identity_orpo(rng, target=40)

    new_orpo_slices = raft_orpo + yesno_orpo + fp_orpo + think_orpo + id_orpo
    clean_new_orpo: List[Dict[str, str]] = []
    for r in new_orpo_slices:
        if is_leaking(r["prompt"]):
            stats_orpo["dropped_new_leak"] += 1
            continue
        if has_unclosed_think(r["chosen"]) or has_forum_meta_chatter(r["chosen"]):
            continue
        clean_new_orpo.append(r)

    orpo_rows.extend(clean_new_orpo)
    rng.shuffle(orpo_rows)
    write_jsonl_atomic(OUT_ORPO_V6, orpo_rows)
    print(
        f"[ORPO-V6] total={len(orpo_rows):,} ctx_ref_kept={ctx_ref_kept} "
        f"added_raft={len(raft_orpo)} yesno={len(yesno_orpo)} fp={len(fp_orpo)} "
        f"think={len(think_orpo)} id={len(id_orpo)} stats={dict(stats_orpo)}"
    )

    # --- 3. Build Hybrid-Think v3 JSONL (post-ORPO tuning, disjoint prompts, majority no-think) ---
    think_rows: List[Dict[str, str]] = []
    think_prompt_keys: Set[str] = set()
    by_think_cap = {"gsm": 850, "math": 550, "py": 400, "repl": 200, "abs": 250}
    by_think_cnt: Counter = Counter()
    shuf_think = list(think_blocks)
    rng.shuffle(shuf_think)
    for blk in shuf_think:
        p, resp = blk.split("\nAssistant:", 1)
        p = p.strip() + "\nAssistant: "
        resp = resp.strip()
        if "<think>" not in resp or "</think>" not in resp or len(resp) > 1400:
            continue
        if has_unclosed_think(resp) or is_leaking(p) or has_forum_meta_chatter(resp):
            continue
        if "<python>" in resp:
            bucket = "repl"
        elif "```python" in resp:
            bucket = "py"
        elif "cannot" in resp.lower() or "not in the provided" in resp.lower() or "no real solution" in resp.lower():
            bucket = "abs"
        elif "word problem" in p.lower():
            bucket = "gsm"
        else:
            bucket = "math"
        if by_think_cnt[bucket] >= by_think_cap[bucket]:
            continue
        nk = norm_text(p)
        if nk in think_prompt_keys:
            continue
        think_prompt_keys.add(nk)
        by_think_cnt[bucket] += 1
        think_rows.append({"prompt": p, "response": resp, "domain": f"think_{bucket}"})

    raft_think = build_raft_think_rows(raft_sft, rng, target=550)
    for r in raft_think:
        nk = norm_text(r["prompt"])
        if nk in think_prompt_keys or is_leaking(r["prompt"]):
            continue
        think_prompt_keys.add(nk)
        think_rows.append(r)

    nothink_pool = [r for r in sft_rows if "<think>" not in r["response"] and "</think>" not in r["response"]]
    rng.shuffle(nothink_pool)
    target_nothink = max(4500, int(len(think_rows) * 1.6))
    nothink_rows: List[Dict[str, str]] = []
    nothink_prompt_keys: Set[str] = set()
    for r in nothink_pool:
        if len(nothink_rows) >= target_nothink:
            break
        nk = norm_text(r["prompt"])
        if nk in think_prompt_keys or nk in nothink_prompt_keys:
            continue
        nothink_prompt_keys.add(nk)
        nothink_rows.append(r)

    overlap = think_prompt_keys & nothink_prompt_keys
    assert not overlap, f"Hybrid think/no-think overlap detected: {len(overlap)}"
    hybrid_rows = think_rows + nothink_rows
    rng.shuffle(hybrid_rows)
    write_jsonl_atomic(OUT_HYBRID_V3, hybrid_rows)
    print(
        f"[HYBRID-V3] total={len(hybrid_rows):,} think={len(think_rows)} ({100*len(think_rows)/len(hybrid_rows):.1f}%) "
        f"nothink={len(nothink_rows)} ({100*len(nothink_rows)/len(hybrid_rows):.1f}%) "
        f"think_buckets={dict(by_think_cnt)} raft_think={len(raft_think)} overlap=0"
    )

    # --- 4. Build Abstain-R1 RLVR pool ---
    abstain_rlvr = build_abstain_rlvr_rows(rc_pairs, entity_docs, is_leaking, rng, total_target=1200)
    for r in abstain_rlvr:
        assert not is_leaking(str(r["prompt"])), "Leak in Abstain-R1 RLVR"
    write_jsonl_atomic(OUT_ABSTAIN_RLVR, abstain_rlvr)
    n_rlvr_ans = sum(1 for r in abstain_rlvr if r["answerable"])
    print(f"[ABSTAIN-RLVR] total={len(abstain_rlvr)} answerable={n_rlvr_ans} unanswerable={len(abstain_rlvr)-n_rlvr_ans}")

    # --- 5. Manifest ---
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "strictly human-authored / programmatic; zero external teacher distillation; zero eval/val leaks",
        "elapsed_sec": round(time.time() - t0, 2),
        "leak_index": {"exact": len(exact), "shingles": len(shingles)},
        "sft_v8": {
            "path": str(OUT_SFT_V8),
            "rows": len(sft_rows),
            "bytes": OUT_SFT_V8.stat().st_size,
            "sha256": sha256_file(OUT_SFT_V8),
            "domains": sft_dom_counts,
            "stats": dict(stats_sft),
            "new_slice_counts": {
                "raft": len(raft_sft),
                "yesno_grounded": len(yesno_sft),
                "false_premise": len(fp_sft),
                "multi_turn": len(mt_sft),
                "identity": len(id_sft),
                "calibration": len(cal_sft),
            },
            "new_leaks": 0,
        },
        "orpo_v6": {
            "path": str(OUT_ORPO_V6),
            "rows": len(orpo_rows),
            "bytes": OUT_ORPO_V6.stat().st_size,
            "sha256": sha256_file(OUT_ORPO_V6),
            "ctx_refusal_kept": ctx_ref_kept,
            "stats": dict(stats_orpo),
            "new_slice_counts": {
                "raft": len(raft_orpo),
                "yesno_grounded": len(yesno_orpo),
                "false_premise": len(fp_orpo),
                "think_preserve": len(think_orpo),
                "identity": len(id_orpo),
            },
            "new_leaks": 0,
        },
        "hybrid_think_v3": {
            "path": str(OUT_HYBRID_V3),
            "rows": len(hybrid_rows),
            "think_rows": len(think_rows),
            "nothink_rows": len(nothink_rows),
            "think_prompt_overlap": 0,
            "bytes": OUT_HYBRID_V3.stat().st_size,
            "sha256": sha256_file(OUT_HYBRID_V3),
        },
        "abstain_rlvr": {
            "path": str(OUT_ABSTAIN_RLVR),
            "rows": len(abstain_rlvr),
            "answerable": n_rlvr_ans,
            "unanswerable": len(abstain_rlvr) - n_rlvr_ans,
            "bytes": OUT_ABSTAIN_RLVR.stat().st_size,
            "sha256": sha256_file(OUT_ABSTAIN_RLVR),
            "new_leaks": 0,
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved manifest -> {OUT_MANIFEST} ({manifest['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
