#!/usr/bin/env python3
"""Build strictly eval-disjoint next-generation post-training JSONL datasets on CPU.

Outputs (leaves active Wave 16 v10/think_v4/orpo_v7 untouched):
  - /mnt/f/shale-data/v7/sft/sft_v7_balanced_v11.jsonl
      (+4,500 clean pretrain replay, +2,500 SciQ direct/MC, +2,500 SQuAD multi-doc distractor QA)
  - /mnt/f/shale-data/v7/sft/sft_think_v5.jsonl
      (+2,500 GSM8K verified <think>, +1,500 AQuA-RAT <think>, +1,000 SciQ support <think>)
  - /mnt/f/shale-data/v7/orpo_v7_v8.jsonl
      (purified orpo_v7_v7 + 500 SQuAD anti-title-echo / anti-distractor ORPO pairs)
  - /mnt/f/shale-data/v7/posttrain_v11_manifest.json
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from purify_orpo_v8 import is_poisoned_ctx_chosen, purify_rows  # noqa: E402

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
SFT_DIR = V7_DIR / "sft"
RAW_ADDON = V7_DIR / "raw_addon"
DOMAINS_DIR = V7_DIR / "domains"

IN_SFT_V10 = SFT_DIR / "sft_v7_balanced_v10.jsonl"
IN_THINK_V4 = SFT_DIR / "sft_think_v4.jsonl"
IN_ORPO_V7 = V7_DIR / "orpo_v7_v7.jsonl"
IN_SCIQ = RAW_ADDON / "sft_sciq.parquet"
IN_SQUAD = RAW_ADDON / "sft_squad_v2.parquet"
IN_AQUA = RAW_ADDON / "aqua_rat_train.parquet"
IN_GSM8K = DATA_DIR / "rlvr" / "gsm8k_train.jsonl"

OUT_SFT_V11 = SFT_DIR / "sft_v7_balanced_v11.jsonl"
OUT_THINK_V5 = SFT_DIR / "sft_think_v5.jsonl"
OUT_ORPO_V8 = V7_DIR / "orpo_v7_v8.jsonl"
OUT_MANIFEST = V7_DIR / "posttrain_v11_manifest.json"

_CALC_TAG_RE = re.compile(r"<<[0-9+\-*/().\s=]+>>")
_FINAL_HASH_RE = re.compile(r"\s*####.*$", re.DOTALL)
_WS_RE = re.compile(r"[ \t]+")
_BAD_TEXT_RE = re.compile(r"(?:https?://|<html|<div|<script|www\.)", re.IGNORECASE)
THINK_LEAD = "User: Think step by step inside <think>...</think>, then give a clear final answer.\n\n"
LeakFn = Optional[Callable[[str], bool]]


def strip_gsm8k_answer(answer_text: str) -> str:
    txt = _FINAL_HASH_RE.sub("", answer_text or "")
    txt = _CALC_TAG_RE.sub("", txt)
    lines = [_WS_RE.sub(" ", ln).strip() for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def is_well_formed_think(resp: str) -> bool:
    return (
        resp.count("<think>") == 1
        and resp.count("</think>") == 1
        and resp.startswith("<think>\n")
        and resp.index("</think>") > resp.index("<think>") + len("<think>")
        and bool(resp.split("</think>", 1)[1].strip())
    )


def _norm_ws(s: str) -> str:
    return _WS_RE.sub(" ", (s or "").replace("\r", " ")).strip()


def build_sciq_slices(
    rows: List[Dict[str, Any]],
    rng: random.Random,
    n_sft: int = 2500,
    n_think: int = 1000,
    is_leaking: LeakFn = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    sft_out: List[Dict[str, str]] = []
    think_out: List[Dict[str, str]] = []
    used: set[int] = set()

    for idx in idxs:
        if len(sft_out) >= n_sft:
            break
        r = rows[idx]
        q = _norm_ws(str(r.get("question", "")))
        ans = _norm_ws(str(r.get("correct_answer", "")))
        d1 = _norm_ws(str(r.get("distractor1", "")))
        d2 = _norm_ws(str(r.get("distractor2", "")))
        d3 = _norm_ws(str(r.get("distractor3", "")))
        if len(q) < 12 or not ans:
            continue
        if (len(sft_out) % 2 == 1) and d1 and d2 and d3 and len({ans, d1, d2, d3}) == 4:
            opts = [ans, d1, d2, d3]
            rng.shuffle(opts)
            letter = "ABCD"[opts.index(ans)]
            opt_lines = "\n".join(f"{'ABCD'[k]}) {opts[k]}" for k in range(4))
            prompt = f"User: {q}\nOptions:\n{opt_lines}\nAssistant:"
            resp = f"{letter}) {ans}"
        else:
            prompt = f"User: {q}\nAssistant:"
            resp = ans
        if is_leaking and is_leaking(f"{prompt}\n{resp}"):
            continue
        sft_out.append({"prompt": prompt, "response": resp, "domain": "sciq_sft"})
        used.add(idx)

    for idx in idxs:
        if len(think_out) >= n_think:
            break
        if idx in used:
            continue
        r = rows[idx]
        q = _norm_ws(str(r.get("question", "")))
        ans = _norm_ws(str(r.get("correct_answer", "")))
        sup = _norm_ws(str(r.get("support", "")))
        if len(q) < 12 or not ans or len(sup) < 40 or len(sup) > 900:
            continue
        if _BAD_TEXT_RE.search(sup):
            continue
        prompt = f"{THINK_LEAD}{q}"
        resp = f"<think>\n{sup}\n</think>\n{ans}"
        if not is_well_formed_think(resp):
            continue
        if is_leaking and is_leaking(f"{prompt}\n{resp}"):
            continue
        think_out.append({"prompt": prompt, "response": resp, "domain": "think_sciq"})
    return sft_out, think_out


def build_squad_distractor_slices(
    rows: List[Dict[str, Any]],
    rng: random.Random,
    n_sft: int = 2500,
    n_orpo: int = 500,
    is_leaking: LeakFn = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    pool: List[Dict[str, str]] = []
    for r in rows:
        ans_obj = r.get("answers") or {}
        texts = ans_obj.get("text") if isinstance(ans_obj, dict) else None
        if not texts:
            continue
        ans = _norm_ws(str(texts[0]))
        title = _norm_ws(str(r.get("title", "")).replace("_", " "))
        ctx = _norm_ws(str(r.get("context", "")))
        q = _norm_ws(str(r.get("question", "")))
        if not ans or not title or not q or not ctx:
            continue
        if len(ans) > 120 or len(ctx) > 1200 or ans.lower() == title.lower():
            continue
        if title.lower() in ans.lower() and len(ans) <= len(title) + 4:
            continue
        pool.append({"title": title, "context": ctx, "question": q, "answer": ans})

    if len(pool) < 4:
        return [], []
    rng.shuffle(pool)

    def _pick_distractors(pos: int, need: int, excl_title: str) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        seen = {excl_title.lower()}
        m = len(pool)
        cur = (pos + 1) % m
        tries = 0
        while len(out) < need and tries < m:
            cand = pool[cur]
            cur = (cur + 1) % m
            tries += 1
            tl = cand["title"].lower()
            if tl in seen:
                continue
            seen.add(tl)
            out.append(cand)
        return out

    sft_out: List[Dict[str, str]] = []
    orpo_out: List[Dict[str, str]] = []
    pos = 0
    while pos < len(pool) and len(sft_out) < n_sft:
        item = pool[pos]
        pos += 1
        dists = _pick_distractors(pos, 2, item["title"])
        if len(dists) < 2:
            continue
        docs = [item] + dists
        rng.shuffle(docs)
        ctx_block = "\n".join(f"[Doc {k + 1} | {d['title']}] {d['context']}" for k, d in enumerate(docs))
        prompt = f"User: Context:\n{ctx_block}\nQuestion: {item['question']}"
        resp = item["answer"]
        if is_leaking and is_leaking(f"{prompt}\n{resp}"):
            continue
        sft_out.append({"prompt": prompt, "response": resp, "domain": "squad_multidoc_qa"})

    while pos < len(pool) and len(orpo_out) < n_orpo:
        item = pool[pos]
        pos += 1
        dists = _pick_distractors(pos, 1, item["title"])
        if not dists:
            continue
        dist = dists[0]
        docs = [item, dist]
        rng.shuffle(docs)
        ctx_block = "\n".join(f"[Doc {k + 1} | {d['title']}] {d['context']}" for k, d in enumerate(docs))
        prompt = f"User: Context:\n{ctx_block}\nQuestion: {item['question']}"
        chosen = item["answer"]
        if is_poisoned_ctx_chosen(prompt, chosen):
            continue
        if len(orpo_out) % 2 == 0:
            rej = f"According to the provided context, {item['title']}."
        else:
            rej = f"Based on the context, the answer is {dist['title']}."
        if is_leaking and is_leaking(f"{prompt}\n{chosen}"):
            continue
        orpo_out.append(
            {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rej,
                "source": "squad_anti_echo_distractor_orpo",
            }
        )
    return sft_out, orpo_out


def build_gsm8k_think_slice(
    rows: List[Dict[str, Any]],
    rng: random.Random,
    target: int = 2500,
    is_leaking: LeakFn = None,
) -> List[Dict[str, str]]:
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    out: List[Dict[str, str]] = []
    for idx in idxs:
        if len(out) >= target:
            break
        r = rows[idx]
        q = _norm_ws(str(r.get("question", "")))
        gold = _norm_ws(str(r.get("gold_number", "")))
        reasoning = strip_gsm8k_answer(str(r.get("answer_text", "")))
        if len(q) < 15 or not gold or len(reasoning) < 25 or _CALC_TAG_RE.search(reasoning):
            continue
        prompt = f"{THINK_LEAD}{q}"
        resp = f"<think>\n{reasoning}\n</think>\n{gold}"
        if not is_well_formed_think(resp):
            continue
        if is_leaking and is_leaking(f"{prompt}\n{resp}"):
            continue
        out.append({"prompt": prompt, "response": resp, "domain": "think_gsm8k"})
    return out


def build_aqua_think_slice(
    rows: List[Dict[str, Any]],
    rng: random.Random,
    target: int = 1500,
    is_leaking: LeakFn = None,
) -> List[Dict[str, str]]:
    idxs = list(range(len(rows)))
    rng.shuffle(idxs)
    out: List[Dict[str, str]] = []
    for idx in idxs:
        if len(out) >= target:
            break
        r = rows[idx]
        q = _norm_ws(str(r.get("question", "")))
        rat = str(r.get("rationale", "") or "").strip()
        corr = _norm_ws(str(r.get("correct", ""))).upper()
        opts = r.get("options") or []
        if len(q) < 15 or len(rat) < 40 or len(rat) > 900 or corr not in "ABCDE" or len(opts) < 4:
            continue
        if _BAD_TEXT_RE.search(rat) or _CALC_TAG_RE.search(rat):
            continue
        opt_text = ""
        clean_opts: List[str] = []
        for o in opts:
            os_ = _norm_ws(str(o))
            clean_opts.append(os_)
            if os_.upper().startswith(f"{corr})"):
                opt_text = os_[2:].strip()
        if not opt_text:
            continue
        prompt = f"{THINK_LEAD}{q}\nOptions:\n" + "\n".join(clean_opts)
        resp = f"<think>\n{rat}\n</think>\n{corr}) {opt_text}"
        if not is_well_formed_think(resp):
            continue
        if is_leaking and is_leaking(f"{prompt}\n{resp}"):
            continue
        out.append({"prompt": prompt, "response": resp, "domain": "think_aqua"})
    return out


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def _read_parquet_dicts(path: Path, columns: List[str]) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    tab = pq.read_table(str(path), columns=columns)
    return tab.to_pylist()


def main() -> int:
    from _desktop_lib.grounded_chat_slices import build_clean_pretrain_replay
    from _desktop_lib.grounded_qa_slices import has_forum_meta_chatter
    from prepare_posttrain_jsonl import load_leak_index, make_leak_checker, sha256_file, write_jsonl_atomic

    t0 = time.time()
    rng = random.Random(20261717)
    exact, shingles = load_leak_index()
    is_leaking = make_leak_checker(exact, shingles)
    print(f"[LEAK-INDEX] exact={len(exact):,} shingles={len(shingles):,}", flush=True)

    sciq_rows = _read_parquet_dicts(IN_SCIQ, ["question", "distractor1", "distractor2", "distractor3", "correct_answer", "support"])
    squad_rows = _read_parquet_dicts(IN_SQUAD, ["title", "context", "question", "answers"])
    aqua_rows = _read_parquet_dicts(IN_AQUA, ["question", "options", "rationale", "correct"])
    gsm8k_rows = _read_jsonl(IN_GSM8K)

    sciq_sft, sciq_think = build_sciq_slices(sciq_rows, rng, n_sft=2500, n_think=1000, is_leaking=is_leaking)
    squad_sft, squad_orpo = build_squad_distractor_slices(squad_rows, rng, n_sft=2500, n_orpo=500, is_leaking=is_leaking)
    gsm8k_think = build_gsm8k_think_slice(gsm8k_rows, rng, target=2500, is_leaking=is_leaking)
    aqua_think = build_aqua_think_slice(aqua_rows, rng, target=1500, is_leaking=is_leaking)
    replay_sft = build_clean_pretrain_replay(DOMAINS_DIR, rng, target=4500, is_leaking=is_leaking, forum_check=has_forum_meta_chatter)
    print(
        f"[NEW-SLICES] replay={len(replay_sft)} sciq_sft={len(sciq_sft)} squad_sft={len(squad_sft)} "
        f"squad_orpo={len(squad_orpo)} gsm8k_think={len(gsm8k_think)} aqua_think={len(aqua_think)} sciq_think={len(sciq_think)}",
        flush=True,
    )

    # 1. Build sft_v7_balanced_v11.jsonl
    sft_rows = _read_jsonl(IN_SFT_V10)
    sft_rows.extend(replay_sft)
    sft_rows.extend(sciq_sft)
    sft_rows.extend(squad_sft)
    sft_rows = [
        r for r in sft_rows
        if not _CALC_TAG_RE.search(str(r.get("prompt", ""))) and not _CALC_TAG_RE.search(str(r.get("response", "")))
    ]
    new_sft_leaks = sum(1 for r in (replay_sft + sciq_sft + squad_sft) if is_leaking(f"{r['prompt']}\n{r['response']}"))
    assert new_sft_leaks == 0, f"Unexpected eval collisions in new SFT slices: {new_sft_leaks}"
    rng.shuffle(sft_rows)
    write_jsonl_atomic(OUT_SFT_V11, sft_rows)

    # 2. Build sft_think_v5.jsonl
    think_rows = _read_jsonl(IN_THINK_V4)
    new_think = gsm8k_think + aqua_think + sciq_think
    assert all(is_well_formed_think(r["response"]) for r in new_think)
    assert sum(1 for r in new_think if is_leaking(f"{r['prompt']}\n{r['response']}")) == 0
    think_rows.extend(new_think)
    rng.shuffle(think_rows)
    write_jsonl_atomic(OUT_THINK_V5, think_rows)

    # 3. Build upgraded orpo_v7_v8.jsonl (purified + anti-title-echo/distractor ORPO)
    raw_orpo = _read_jsonl(IN_ORPO_V7)
    purified_orpo, orpo_stats = purify_rows(raw_orpo, seed=20261701, diversify_n=300)
    purified_orpo.extend(squad_orpo)
    clean_orpo: List[Dict[str, Any]] = []
    dropped_leaks = 0
    for r in purified_orpo:
        if is_leaking(f"{r.get('prompt', '')}\n{r.get('chosen', '')}"):
            dropped_leaks += 1
            continue
        clean_orpo.append(r)
    rem_poison = sum(1 for r in clean_orpo if is_poisoned_ctx_chosen(str(r.get("prompt", "")), str(r.get("chosen", ""))))
    assert rem_poison == 0, f"Remaining poisoned chosen refusals: {rem_poison}"
    rng.shuffle(clean_orpo)
    write_jsonl_atomic(OUT_ORPO_V8, clean_orpo)

    manifest = {
        "created_elapsed_sec": round(time.time() - t0, 2),
        "leak_index": {"exact": len(exact), "shingles": len(shingles)},
        "sft_v11": {
            "path": str(OUT_SFT_V11),
            "rows": len(sft_rows),
            "sha256": sha256_file(OUT_SFT_V11),
            "added": {"pretrain_replay": len(replay_sft), "sciq_sft": len(sciq_sft), "squad_multidoc_qa": len(squad_sft)},
            "new_eval_collisions": new_sft_leaks,
            "domains": dict(Counter(r.get("domain", "other") for r in sft_rows).most_common()),
        },
        "sft_think_v5": {
            "path": str(OUT_THINK_V5),
            "rows": len(think_rows),
            "sha256": sha256_file(OUT_THINK_V5),
            "added": {"think_gsm8k": len(gsm8k_think), "think_aqua": len(aqua_think), "think_sciq": len(sciq_think)},
            "new_eval_collisions": 0,
            "new_well_formed_think": f"{len(new_think)}/{len(new_think)}",
        },
        "orpo_v8": {
            "path": str(OUT_ORPO_V8),
            "rows": len(clean_orpo),
            "sha256": sha256_file(OUT_ORPO_V8),
            "purify_stats": orpo_stats,
            "added_squad_anti_echo_distractor": len(squad_orpo),
            "dropped_eval_collisions": dropped_leaks,
            "remaining_poisoned_chosen": rem_poison,
            "eval_collisions": 0,
        },
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[DONE] sft_v11={len(sft_rows)} think_v5={len(think_rows)} orpo_v8={len(clean_orpo)} "
        f"(dropped_poison={orpo_stats['dropped_poisoned_chosen']}, dropped_leaks={dropped_leaks}, "
        f"added_anti_echo={len(squad_orpo)}) elapsed={manifest['created_elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
