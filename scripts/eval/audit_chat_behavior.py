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
from _eval_lib.serve_client import ShaleServeClient  # noqa: E402

DIRTY_CTX_RE = re.compile(r"\{\{|\}\}|thumb\||<(?:ref|div|span|br)\b|&nbsp;", re.IGNORECASE)
HEADER_ECHO_RE = re.compile(r"^\s*\[(?:Wiki|Retro-SDK|Frontier-Blog|Shale Docs|Man\()[^\]]*\]\s*$", re.IGNORECASE)
YESNO_RE = re.compile(r"^\s*(?:yes|no)\b", re.IGNORECASE)
LEAD_PUNCT_RE = re.compile(r"^\s*[-:,.;!?]+")
CONF_BLEED_RE = re.compile(r"\bconfidence\s*:\s*\d+%", re.IGNORECASE)
PERSONA_LEAK_RE = re.compile(
    r"\b(?:professional writer|blogger|former colleague|speaker for various|podcast|"
    r"i(?:'m| am) a (?:beginner|student|developer|software engineer|programmer|freelancer|teacher|hobbyist)(?:\s+in)?|"
    r"i(?:'ve| have) been (?:learning|studying|working (?:on|with|as))\b[^.\n]{0,40}\bfor\b|"
    r"my day job)\b",
    re.IGNORECASE,
)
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


def run_heldout_audit(args: argparse.Namespace, is_win_exe: bool, eval_dir: Path, srv: Any = None) -> Dict[str, Any]:
    nq_rows = RQE.load_jsonl(eval_dir / "nq_open_val_200.jsonl")[: args.nq_n]
    nq_recs = []
    for row in nq_rows:
        if srv is not None:
            pred, ctx = srv.chat_complete(
                [{"role": "user", "content": row["question"]}],
                max_tokens=args.tokens, temperature=args.temp,
                no_repeat_ngram=args.no_repeat_ngram, use_rag=True, rag_k=args.rag_k,
            )
        else:
            pred, ctx = RQE.invoke_generate(args, is_win_exe, row["question"], use_rag=True)
        g = RQE.grade_answer(pred, row["answers"], think_eval=args.think_eval)
        ans_clean = RQE.strip_think(pred)[0] if args.think_eval else pred
        rag_hit = any(RQE.contains_alias(ctx, a) for a in row["answers"]) if ctx else False
        dirty = bool(DIRTY_CTX_RE.search(ctx)) if ctx else False
        nq_recs.append({
            "id": row["id"], "q": row["question"], "pred": pred, "answers": row["answers"],
            "rag_hit": rag_hit, "dirty_ctx": dirty, "header_echo": bool(HEADER_ECHO_RE.match(ans_clean)),
            "empty_reply": not ans_clean.strip(), "leading_punct": bool(LEAD_PUNCT_RE.match(ans_clean)),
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
        "empty_reply_rate": round(sum(1 for r in nq_recs if r["empty_reply"]) / len(nq_recs), 4) if nq_recs else 0.0,
        "leading_punct_rate": round(sum(1 for r in nq_recs if r["leading_punct"]) / len(nq_recs), 4) if nq_recs else 0.0,
        "header_echo_count": sum(1 for r in nq_recs if r["header_echo"]),
    }

    hp_rows = RQE.load_jsonl(eval_dir / "hotpot_distractor_val_150.jsonl")[: args.hotpot_n]
    hp_prompts = [f"Context: {r['context']}\nQuestion: {r['question']}" for r in hp_rows]
    if srv is not None:
        hp_preds = [
            srv.chat_complete(
                [{"role": "user", "content": p}],
                max_tokens=args.tokens, temperature=args.temp,
                no_repeat_ngram=args.no_repeat_ngram, use_rag=False,
            )[0]
            for p in hp_prompts
        ]
    else:
        hp_preds = RQE.invoke_gen_batch(args, is_win_exe, hp_prompts, eval_dir)
    hp_recs = []
    for row, pred in zip(hp_rows, hp_preds):
        g = RQE.grade_answer(pred, row["answers"], think_eval=args.think_eval)
        ans_clean = RQE.strip_think(pred)[0] if args.think_eval else pred
        hp_recs.append({
            "id": row["id"], "q": row["question"], "pred": pred, "answers": row["answers"],
            "bare_span": _word_count(ans_clean) <= 4 and not g["is_refusal"],
            "empty_reply": not ans_clean.strip(), "leading_punct": bool(LEAD_PUNCT_RE.match(ans_clean)), **g,
        })
    hp_sum = {
        "n": len(hp_recs),
        "contains": round(sum(r["contains"] for r in hp_recs) / len(hp_recs), 4) if hp_recs else 0.0,
        "f1": round(sum(r["f1"] for r in hp_recs) / len(hp_recs), 4) if hp_recs else 0.0,
        "false_refusal_rate": round(sum(1 for r in hp_recs if r["is_refusal"]) / len(hp_recs), 4) if hp_recs else 0.0,
        "bare_span_rate": round(sum(1 for r in hp_recs if r["bare_span"]) / len(hp_recs), 4) if hp_recs else 0.0,
        "empty_reply_rate": round(sum(1 for r in hp_recs if r["empty_reply"]) / len(hp_recs), 4) if hp_recs else 0.0,
        "leading_punct_rate": round(sum(1 for r in hp_recs if r["leading_punct"]) / len(hp_recs), 4) if hp_recs else 0.0,
    }

    cq_convs = RQE.load_jsonl(eval_dir / "coqa_multiturn_val_150.jsonl")[: args.coqa_convs]
    cq_recs = []
    for conv in cq_convs:
        parts: List[str] = []
        messages: List[Dict[str, str]] = []
        prev_pred = ""
        for idx, turn in enumerate(conv["turns"]):
            u_text = f"Context: {conv['story']}\nQuestion: {turn['question']}" if idx == 0 else turn["question"]
            if srv is not None:
                messages.append({"role": "user", "content": u_text})
                pred, _ = srv.chat_complete(
                    messages, max_tokens=args.tokens, temperature=args.temp,
                    no_repeat_ngram=args.no_repeat_ngram, use_rag=False,
                )
                messages.append({"role": "assistant", "content": pred})
            else:
                prompt = u_text if idx == 0 else "\n".join(parts) + f"\nUser: {turn['question']}"
                pred, _ = RQE.invoke_generate(args, is_win_exe, prompt, use_rag=False)
                parts.append(f"Context: {conv['story']}\nQuestion: {turn['question']}" if idx == 0 else f"User: {turn['question']}")
                parts.append(f"Assistant: {pred}")
            g = RQE.grade_answer(pred, turn["answers"], think_eval=args.think_eval)
            ans_clean = RQE.strip_think(pred)[0] if args.think_eval else pred
            repeated = (idx > 0 and RQE.norm_ans(ans_clean) != "" and RQE.norm_ans(ans_clean) == RQE.norm_ans(prev_pred))
            cq_recs.append({"id": conv["id"], "turn": turn["turn"], "q": turn["question"], "pred": pred, "answers": turn["answers"], "repeated": repeated, "empty_reply": not ans_clean.strip(), **g})
            prev_pred = ans_clean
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
        "empty_reply_rate": round(sum(1 for r in cq_recs if r["empty_reply"]) / len(cq_recs), 4) if cq_recs else 0.0,
    }
    return {
        "nq_open": {"summary": nq_sum, "records": nq_recs},
        "hotpot_distractor": {"summary": hp_sum, "records": hp_recs},
        "coqa_multiturn": {"summary": cq_sum, "records": cq_recs},
    }


def run_structural_probes(args: argparse.Namespace, is_win_exe: bool, srv: Any = None) -> Dict[str, Any]:
    out_recs = []
    for p in PROBES:
        if srv is not None:
            pred, ctx = srv.chat_complete(
                [{"role": "user", "content": p["q"]}],
                max_tokens=args.tokens, temperature=args.temp,
                no_repeat_ngram=args.no_repeat_ngram, use_rag=True, rag_k=args.rag_k,
            )
        else:
            pred, ctx = RQE.invoke_generate(args, is_win_exe, p["q"], use_rag=True)
        ans_clean = RQE.strip_think(pred)[0] if args.think_eval else pred
        flags: List[str] = []
        is_ref = bool(RQE.REFUSAL_RE.search(ans_clean))
        ent = p.get("entity", "")
        ent_in_ctx = bool(ent and ent in ctx.lower()) if ctx else False
        if not ans_clean.strip():
            flags.append("empty_reply")
        elif LEAD_PUNCT_RE.match(ans_clean):
            flags.append("leading_punct")
        if CONF_BLEED_RE.search(ans_clean):
            flags.append("confidence_bleed")
        if PERSONA_LEAK_RE.search(ans_clean):
            flags.append("persona_leak")
        if FORUM_BLEED_RE.search(ans_clean):
            flags.append("forum_bleed")
        if HEADER_ECHO_RE.match(ans_clean):
            flags.append("header_echo")
        if ctx and DIRTY_CTX_RE.search(ctx):
            flags.append("dirty_ctx")

        cat = p["cat"]
        if cat == "open_ended_rag":
            if not ent_in_ctx:
                flags.append("entity_miss")
            if is_ref and ent_in_ctx:
                flags.append("false_refusal")
            elif not is_ref and _word_count(ans_clean) < 8:
                flags.append("short_span_collapse")
        elif cat == "yesno_rag":
            if not ent_in_ctx:
                flags.append("entity_miss")
            if is_ref and ent_in_ctx:
                flags.append("false_refusal")
            elif not is_ref and not YESNO_RE.match(ans_clean):
                flags.append("missing_yesno")
        elif cat == "false_premise_rag":
            if not CORRECTION_RE.search(ans_clean) and not is_ref:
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
    ap.add_argument("--rag-embed", default="")
    ap.add_argument("--rag-k", type=int, default=3)
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--kv", default="fp32")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=4)
    ap.add_argument("--chat-fmt", action="store_true", default=True)
    ap.add_argument("--think-eval", action="store_true")
    ap.add_argument("--spawn-server", action="store_true")
    ap.add_argument("--server-url", default="")
    ap.add_argument("--port", type=int, default=8149)
    ap.add_argument("--nq-n", type=int, default=20)
    ap.add_argument("--hotpot-n", type=int, default=20)
    ap.add_argument("--coqa-convs", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.backend in RQE.GPU_BACKENDS and not args.allow_gpu:
        raise SystemExit(f"Refusing GPU backend '{args.backend}' without --allow-gpu.")
    if args.think_eval and args.tokens <= 48:
        args.tokens = 320

    is_win_exe = args.shale.lower().endswith(".exe")
    eval_dir = Path(args.eval_dir)
    t0 = time.time()

    if args.spawn_server or args.server_url:
        with ShaleServeClient(
            server_url=args.server_url, spawn_server=args.spawn_server,
            shale=args.shale, model=args.model, bpe=args.bpe,
            rag=args.rag, rag_embed=args.rag_embed, rag_k=args.rag_k,
            backend=args.backend, threads=args.threads, kv=args.kv, port=args.port, to_bin_path=RQE.to_bin_path,
        ) as active_srv:
            heldout = run_heldout_audit(args, is_win_exe, eval_dir, srv=active_srv)
            probes = run_structural_probes(args, is_win_exe, srv=active_srv)
    else:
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
