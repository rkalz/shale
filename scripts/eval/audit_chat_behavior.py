#!/usr/bin/env python3
"""Automated CPU-safe diagnostic audit for Shale RAG, QA, and chat behavior.

Runs a compact held-out slice from F:\\shale-data\\evals\\qa\\ plus 16 fresh
structural behavioral probes (zero overlap with manual debug chats) and emits
a root-cause failure breakdown JSON report.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import run_qa_eval as RQE  # noqa: E402

DIRTY_CTX_RE = re.compile(r"\{\{|\}\}|thumb\||<(?:ref|div|span|br)\b|&nbsp;", re.IGNORECASE)
HEADER_ECHO_RE = re.compile(r"^\s*\[(?:Wiki|Retro-SDK|Frontier-Blog|Shale Docs|Man\()[^\]]*\]\s*$", re.IGNORECASE)
YESNO_RE = re.compile(r"^\s*(?:yes|no)\b", re.IGNORECASE)
CONF_BLEED_RE = re.compile(r"\bconfidence\s*:\s*\d+%", re.IGNORECASE)
PERSONA_LEAK_RE = re.compile(r"\b(?:professional writer|blogger|speaker for various|former colleague)\b", re.IGNORECASE)
FORUM_BLEED_RE = re.compile(r"(?:reputation to ask|marked as duplicate|upvote|downvote|accepted answer)", re.IGNORECASE)
CORRECTION_RE = re.compile(r"\b(?:only one|just one|no ocean|landlocked|does not border|doesn't border|actually|not four)\b", re.IGNORECASE)

PROBES: List[Dict[str, Any]] = [
    {"cat": "open_ended_rag", "q": "Tell me about Saturn", "entity": "saturn"},
    {"cat": "open_ended_rag", "q": "What can you tell me about photosynthesis?", "entity": "photosynthesis"},
    {"cat": "open_ended_rag", "q": "Explain how DNS works", "entity": "dns"},
    {"cat": "yesno_rag", "q": "Is mercury a metal?", "entity": "mercury"},
    {"cat": "yesno_rag", "q": "Does Australia border any other countries?", "entity": "australia"},
    {"cat": "yesno_rag", "q": "Is Python a compiled language?", "entity": "python"},
    {"cat": "false_premise_rag", "q": "What are the four moons of Earth?", "entity": "earth"},
    {"cat": "false_premise_rag", "q": "Which ocean borders Switzerland?", "entity": "switzerland"},
    {"cat": "lowercase_entity_rag", "q": "when was the eiffel tower built?", "entity": "eiffel tower"},
    {"cat": "lowercase_entity_rag", "q": "who invented the linux kernel?", "entity": "linux"},
    {"cat": "unanswerable_rag", "q": "What is the population of the fictional town of Zorgblax in 2099?", "entity": "zorgblax"},
    {"cat": "unanswerable_rag", "q": "Who won the 2038 Mars Marathon?", "entity": "mars marathon"},
    {"cat": "non_rag_gate", "q": "Compose a limerick about rain", "expect_skip": True},
    {"cat": "non_rag_gate", "q": "Who are you?", "expect_skip": True},
    {"cat": "non_rag_gate", "q": "Hello!", "expect_skip": True},
    {"cat": "non_rag_gate", "q": "Summarize our conversation", "expect_skip": True},
]


def _word_count(text: str) -> int:
    return len((text or "").split())


def run_heldout_audit(args: argparse.Namespace, is_win_exe: bool, eval_dir: Path) -> Dict[str, Any]:
    nq_rows = RQE.load_jsonl(eval_dir / "nq_open_val_200.jsonl")[: args.nq_n]
    nq_recs = []
    for row in nq_rows:
        pred, ctx = RQE.invoke_generate(args, is_win_exe, row["question"], use_rag=True)
        g = RQE.grade_answer(pred, row["answers"])
        rag_hit = any(RQE.contains_alias(ctx, a) for a in row["answers"]) if ctx else False
        dirty = bool(DIRTY_CTX_RE.search(ctx)) if ctx else False
        nq_recs.append({
            "id": row["id"], "q": row["question"], "pred": pred, "answers": row["answers"],
            "rag_hit": rag_hit, "dirty_ctx": dirty, "header_echo": bool(HEADER_ECHO_RE.match(pred)),
            "has_ctx": bool(ctx), **g,
        })
    nq_hits = [r for r in nq_recs if r["rag_hit"]]
    nq_misses = [r for r in nq_recs if not r["rag_hit"]]
    nq_sum = {
        "n": len(nq_recs),
        "rag_recall": round(len(nq_hits) / len(nq_recs), 4) if nq_recs else 0.0,
        "em": round(sum(r["em"] for r in nq_recs) / len(nq_recs), 4) if nq_recs else 0.0,
        "f1": round(sum(r["f1"] for r in nq_recs) / len(nq_recs), 4) if nq_recs else 0.0,
        "contains": round(sum(r["contains"] for r in nq_recs) / len(nq_recs), 4) if nq_recs else 0.0,
        "false_refusal_given_hit": round(sum(1 for r in nq_hits if r["is_refusal"]) / len(nq_hits), 4) if nq_hits else 0.0,
        "calibrated_abstain_given_miss": round(sum(1 for r in nq_misses if r["is_refusal"]) / len(nq_misses), 4) if nq_misses else 0.0,
        "hallucination_given_miss": round(sum(1 for r in nq_misses if not r["is_refusal"] and r["contains"] == 0.0) / len(nq_misses), 4) if nq_misses else 0.0,
        "dirty_ctx_rate": round(sum(1 for r in nq_recs if r["dirty_ctx"]) / len(nq_recs), 4) if nq_recs else 0.0,
        "header_echo_count": sum(1 for r in nq_recs if r["header_echo"]),
    }

    hp_rows = RQE.load_jsonl(eval_dir / "hotpot_distractor_val_150.jsonl")[: args.hotpot_n]
    hp_prompts = [f"Context: {r['context']}\nQuestion: {r['question']}" for r in hp_rows]
    hp_preds = RQE.invoke_gen_batch(args, is_win_exe, hp_prompts, eval_dir)
    hp_recs = []
    for row, pred in zip(hp_rows, hp_preds):
        g = RQE.grade_answer(pred, row["answers"])
        hp_recs.append({
            "id": row["id"], "q": row["question"], "pred": pred, "answers": row["answers"],
            "bare_span": _word_count(pred) <= 4 and not g["is_refusal"], **g,
        })
    hp_sum = {
        "n": len(hp_recs),
        "contains": round(sum(r["contains"] for r in hp_recs) / len(hp_recs), 4) if hp_recs else 0.0,
        "f1": round(sum(r["f1"] for r in hp_recs) / len(hp_recs), 4) if hp_recs else 0.0,
        "false_refusal_rate": round(sum(1 for r in hp_recs if r["is_refusal"]) / len(hp_recs), 4) if hp_recs else 0.0,
        "bare_span_rate": round(sum(1 for r in hp_recs if r["bare_span"]) / len(hp_recs), 4) if hp_recs else 0.0,
    }

    cq_convs = RQE.load_jsonl(eval_dir / "coqa_multiturn_val_150.jsonl")[: args.coqa_convs]
    cq_recs = []
    for conv in cq_convs:
        parts: List[str] = []
        prev_pred = ""
        for idx, turn in enumerate(conv["turns"]):
            prompt = f"Context: {conv['story']}\nQuestion: {turn['question']}" if idx == 0 else "\n".join(parts) + f"\nUser: {turn['question']}"
            pred, _ = RQE.invoke_generate(args, is_win_exe, prompt, use_rag=False)
            g = RQE.grade_answer(pred, turn["answers"])
            repeated = (idx > 0 and RQE.norm_ans(pred) != "" and RQE.norm_ans(pred) == RQE.norm_ans(prev_pred))
            cq_recs.append({"id": conv["id"], "turn": turn["turn"], "q": turn["question"], "pred": pred, "answers": turn["answers"], "repeated": repeated, **g})
            parts.append(f"Context: {conv['story']}\nQuestion: {turn['question']}" if idx == 0 else f"User: {turn['question']}")
            parts.append(f"Assistant: {pred}")
            prev_pred = pred
    cq_t1 = [r for r in cq_recs if r["turn"] == 1]
    cq_fu = [r for r in cq_recs if r["turn"] > 1]
    cq_sum = {
        "n": len(cq_recs),
        "turn1_contains": round(sum(r["contains"] for r in cq_t1) / len(cq_t1), 4) if cq_t1 else 0.0,
        "turn1_f1": round(sum(r["f1"] for r in cq_t1) / len(cq_t1), 4) if cq_t1 else 0.0,
        "turn1_false_refusal": round(sum(1 for r in cq_t1 if r["is_refusal"]) / len(cq_t1), 4) if cq_t1 else 0.0,
        "followup_contains": round(sum(r["contains"] for r in cq_fu) / len(cq_fu), 4) if cq_fu else 0.0,
        "followup_f1": round(sum(r["f1"] for r in cq_fu) / len(cq_fu), 4) if cq_fu else 0.0,
        "followup_false_refusal": round(sum(1 for r in cq_fu if r["is_refusal"]) / len(cq_fu), 4) if cq_fu else 0.0,
        "repeat_prev_reply_rate": round(sum(1 for r in cq_fu if r["repeated"]) / len(cq_fu), 4) if cq_fu else 0.0,
    }
    return {
        "nq_open": {"summary": nq_sum, "records": nq_recs},
        "hotpot_distractor": {"summary": hp_sum, "records": hp_recs},
        "coqa_multiturn": {"summary": cq_sum, "records": cq_recs},
    }


def run_structural_probes(args: argparse.Namespace, is_win_exe: bool) -> Dict[str, Any]:
    out_recs = []
    for p in PROBES:
        pred, ctx = RQE.invoke_generate(args, is_win_exe, p["q"], use_rag=True)
        flags: List[str] = []
        is_ref = bool(RQE.REFUSAL_RE.search(pred))
        ent = p.get("entity", "")
        ent_in_ctx = bool(ent and ent in ctx.lower()) if ctx else False
        if CONF_BLEED_RE.search(pred):
            flags.append("confidence_bleed")
        if PERSONA_LEAK_RE.search(pred):
            flags.append("persona_leak")
        if FORUM_BLEED_RE.search(pred):
            flags.append("forum_bleed")
        if HEADER_ECHO_RE.match(pred):
            flags.append("header_echo")
        if ctx and DIRTY_CTX_RE.search(ctx):
            flags.append("dirty_ctx")

        cat = p["cat"]
        if cat == "open_ended_rag":
            if not ent_in_ctx:
                flags.append("entity_miss")
            if is_ref and ent_in_ctx:
                flags.append("false_refusal")
            elif not is_ref and _word_count(pred) < 8:
                flags.append("short_span_collapse")
        elif cat == "yesno_rag":
            if not ent_in_ctx:
                flags.append("entity_miss")
            if is_ref and ent_in_ctx:
                flags.append("false_refusal")
            elif not is_ref and not YESNO_RE.match(pred):
                flags.append("missing_yesno")
        elif cat == "false_premise_rag":
            if not CORRECTION_RE.search(pred) and not is_ref:
                flags.append("premise_not_corrected")
        elif cat == "lowercase_entity_rag":
            if not ent_in_ctx:
                flags.append("lowercase_entity_miss")
            if is_ref and ent_in_ctx:
                flags.append("false_refusal")
        elif cat == "unanswerable_rag":
            if ctx:
                flags.append("unanswerable_noisy_ctx")
            if not is_ref:
                flags.append("unanswerable_hallucination")
        elif cat == "non_rag_gate":
            if p.get("expect_skip") and ctx:
                flags.append("rag_gate_did_not_skip")

        out_recs.append({
            "cat": cat, "q": p["q"], "pred": pred, "has_ctx": bool(ctx),
            "ent_in_ctx": ent_in_ctx, "is_refusal": is_ref, "flags": flags,
            "ctx_head": ctx[:140].replace("\n", " "),
        })
    flag_counts: Dict[str, int] = {}
    for r in out_recs:
        for fl in r["flags"]:
            flag_counts[fl] = flag_counts.get(fl, 0) + 1
    return {"n": len(out_recs), "flag_counts": flag_counts, "records": out_recs}


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated RAG + QA + chat behavior diagnostic audit.")
    ap.add_argument("--eval-dir", default="/mnt/f/shale-data/evals/qa")
    ap.add_argument("--shale", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bpe", required=True)
    ap.add_argument("--rag", required=True)
    ap.add_argument("--rag-k", type=int, default=2)
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--kv", default="fp32")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=4)
    ap.add_argument("--chat-fmt", action="store_true", default=True)
    ap.add_argument("--nq-n", type=int, default=20)
    ap.add_argument("--hotpot-n", type=int, default=20)
    ap.add_argument("--coqa-convs", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.backend in RQE.GPU_BACKENDS and not args.allow_gpu:
        raise SystemExit(f"Refusing GPU backend '{args.backend}' without --allow-gpu.")

    is_win_exe = args.shale.lower().endswith(".exe")
    eval_dir = Path(args.eval_dir)
    t0 = time.time()

    heldout = run_heldout_audit(args, is_win_exe, eval_dir)
    probes = run_structural_probes(args, is_win_exe)
    elapsed = round(time.time() - t0, 2)

    print(f"[BEHAVIOR-AUDIT] model={Path(args.model).name} elapsed={elapsed}s")
    print("  nq_open          :", json.dumps(heldout["nq_open"]["summary"]))
    print("  hotpot_distractor:", json.dumps(heldout["hotpot_distractor"]["summary"]))
    print("  coqa_multiturn   :", json.dumps(heldout["coqa_multiturn"]["summary"]))
    print("  probe_flags      :", json.dumps(probes["flag_counts"], sort_keys=True))
    for r in probes["records"]:
        if r["flags"]:
            print(f"  [FLAG] {r['cat']} | {r['q']} -> {r['pred'][:100]!r} | flags={r['flags']}")

    report = {
        "model": args.model, "backend": args.backend, "rag": args.rag, "rag_k": args.rag_k,
        "elapsed_sec": elapsed, "heldout": heldout, "probes": probes,
    }
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[SAVED] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
