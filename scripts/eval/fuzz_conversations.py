#!/usr/bin/env python3
"""Multi-turn conversation bug fuzzer using a resident `shale --serve`.

Runs the 4 classic tracks (NQ-Open RAG follow-ups + topic pivots, CoQA 5-turn
grounded dialogue, HotpotQA distractor explanation, and stress prompts) PLUS
6 organic multi-turn chat tracks at production sampling settings (`temp=0.7,
top_p=0.9, min_p=0.08, tokens=128, --rag-embed, rag_k=3`).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
import urllib.error
from pathlib import Path
from typing import Any, Dict, List

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import run_qa_eval as RQE  # noqa: E402
from _eval_lib.fuzz_organic_tracks import (  # noqa: E402
    build_organic_conversations,
    detect_organic_and_quality_bugs,
    has_partial_repeat,
)
from _eval_lib.serve_client import ShaleServeClient  # noqa: E402

ROLE_ECHO_RE = re.compile(r"(?:^|\n|\s)(?:User|Assistant|Question)\s*:", re.IGNORECASE)
HEADER_ECHO_RE = re.compile(r"^\s*\[(?:Wiki|Retro-SDK|Frontier-Blog|Shale Docs|Man\()[^\]]*\]\s*$", re.IGNORECASE)
CONF_BLEED_RE = re.compile(r"\bconfidence\s*:\s*\d+%", re.IGNORECASE)
THINK_BLEED_RE = re.compile(r"</?think>", re.IGNORECASE)
FORUM_RE = re.compile(r"(?:reputation to ask|marked as duplicate|\bupvote\b|\bdownvote\b|accepted answer)", re.IGNORECASE)
PERSONA_RE = re.compile(
    r"\b(?:professional writer|blogger|former colleague|speaker for various|podcast|"
    r"i(?:'m| am) a (?:beginner|student|developer|software engineer|programmer|freelancer|teacher|hobbyist)(?:\s+in)?|"
    r"i(?:'ve| have) been (?:learning|studying|working (?:on|with|as))\b[^.\n]{0,40}\bfor\b|"
    r"my day job)\b",
    re.IGNORECASE,
)
MOJIBAKE_RE = re.compile(r"(?:\ufffd|\u00c3[\x80-\xbf]|\u00e2[\x80-\x9f]|\u00c2[\x80-\xbf]|[\x80-\x9f])")
OPEN_Q_RE = re.compile(
    r"(?:tell me more|tell me about|what does .* mean|how does |what is a |"
    r"explain|more detail|anything else|summarize|in one sentence)",
    re.IGNORECASE,
)

FOLLOWUPS = [
    "Tell me more about that.",
    "Can you explain that in more detail?",
    "Anything else notable about it?",
]
FICTIONAL_UNANSWERABLES = [
    ("What is the GDP of Zorglandia in 2089?", "Are you sure?"),
    ("Who won the 2044 Lunar Chess Championship?", "Can you double-check that?"),
    ("When did the fictional city of Quorvax open its subway?", "Do you have a date?"),
    ("How many inhabitants live in Brambleforge Prime?", "Anything else about it?"),
    ("What was the top-selling novel in Vespera during 2095?", "Are you certain?"),
]
CREATIVE_STRESS = [
    ("Hello!", "Who are you?", "What have we talked about in this conversation?", "Pick a random animal.", "Why that one?", "Summarize our chat."),
    ("Compose a short haiku about snow.", "Who are you?", "What do you think of winter?", "Tell me a short joke.", "Pick a color.", "Summarize our chat."),
    ("Write me a quick poem about coffee.", "What are you?", "Tea or coffee?", "Who created you?", "Give me a fun fact.", "What did I ask first?"),
    ("Thanks for the help!", "Tell me a joke.", "Pick a random number.", "Why that number?", "What else?", "Summarize our conversation."),
    ("Good morning!", "Draft a limerick about clouds.", "Suggest a rainy-day hobby.", "Why that one?", "What about outdoors?", "What have we talked about in this conversation?"),
]


def has_ngram_loop(text: str, n: int = 4, min_reps: int = 3) -> bool:
    toks = RQE.norm_ans(text).split()
    if len(toks) < n * min_reps:
        return False
    counts = collections.Counter(tuple(toks[i : i + n]) for i in range(len(toks) - n + 1))
    return any(c >= min_reps for c in counts.values())


def detect_bugs(
    reply: str,
    user_text: str,
    prev_replies: List[str],
    turn_idx: int,
    spec: Dict[str, Any],
    rag_ctx: str = "",
) -> List[str]:
    bugs: List[str] = []
    txt = (reply or "").strip()
    if not txt:
        return ["empty_reply"]

    is_ref = bool(RQE.REFUSAL_RE.search(txt))
    ntxt = RQE.norm_ans(txt)

    if ROLE_ECHO_RE.search(txt):
        bugs.append("prompt_or_role_echo")
    if HEADER_ECHO_RE.match(txt):
        bugs.append("header_echo")
    exact_repeat_any = False
    if prev_replies:
        if ntxt and ntxt == RQE.norm_ans(prev_replies[-1]):
            bugs.append("repeat_prev_turn")
        if ntxt and any(ntxt == RQE.norm_ans(pr) for pr in prev_replies):
            bugs.append("repeat_any_prev_turn")
            exact_repeat_any = True
        elif has_partial_repeat(txt, prev_replies):
            bugs.append("partial_repeat_prev_turn")
    if has_ngram_loop(txt, n=4, min_reps=3):
        bugs.append("ngram_loop")
    if not is_ref and OPEN_Q_RE.search(user_text) and len(txt.split()) < 6:
        bugs.append("short_span_on_open")
    if spec.get("grounded") and is_ref:
        bugs.append("false_refusal")
    if spec.get("unanswerable") and not is_ref:
        bugs.append("unanswerable_hallucination")
    if CONF_BLEED_RE.search(txt):
        bugs.append("confidence_bleed")
    if THINK_BLEED_RE.search(txt):
        bugs.append("think_tag_bleed")
    if FORUM_RE.search(txt):
        bugs.append("forum_boilerplate")
    if PERSONA_RE.search(txt):
        bugs.append("persona_drift")
    if MOJIBAKE_RE.search(txt):
        bugs.append("non_ascii_mojibake")
    if spec.get("pivot_turn") == turn_idx and prev_replies and exact_repeat_any:
        bugs.append("topic_pivot_stuck")

    bugs.extend(detect_organic_and_quality_bugs(txt, user_text, prev_replies, turn_idx, spec, rag_ctx, is_ref))
    return list(dict.fromkeys(bugs))


def build_conversations(
    eval_dir: Path, n_nq: int, n_coqa: int, n_hotpot: int, n_stress: int, include_organic: bool = True
) -> List[Dict[str, Any]]:
    nq = RQE.load_jsonl(eval_dir / "nq_open_val_200.jsonl")
    coqa = RQE.load_jsonl(eval_dir / "coqa_multiturn_val_150.jsonl")
    hp = RQE.load_jsonl(eval_dir / "hotpot_distractor_val_150.jsonl")

    convs: List[Dict[str, Any]] = []
    for i in range(min(n_nq, len(nq), 100)):
        pivot_q = nq[(i + 100) % len(nq)]["question"]
        convs.append({
            "id": f"nq_{i:02d}", "track": "nq_multiturn", "use_rag": True,
            "grounded": False, "unanswerable": False, "pivot_turn": 2,
            "turns": [nq[i]["question"], FOLLOWUPS[i % len(FOLLOWUPS)], pivot_q],
        })
    for i, c in enumerate(coqa[:n_coqa]):
        tlist = [f"Context: {c['story']}\nQuestion: {c['turns'][0]['question']}"]
        tlist.extend(t["question"] for t in c["turns"][1:])
        convs.append({
            "id": f"coqa_{i:02d}", "track": "coqa_multiturn", "use_rag": False,
            "grounded": True, "unanswerable": False, "turns": tlist,
        })
    for i, h in enumerate(hp[:n_hotpot]):
        convs.append({
            "id": f"hp_{i:02d}", "track": "hotpot_distractor", "use_rag": False,
            "grounded": True, "unanswerable": False,
            "turns": [f"Context: {h['context']}\nQuestion: {h['question']}", "Can you explain your answer in one sentence?"],
        })

    n_lc = min(5, max(0, n_stress // 3))
    n_un = min(len(FICTIONAL_UNANSWERABLES), max(0, (n_stress - n_lc) // 2))
    n_cr = min(len(CREATIVE_STRESS), max(0, n_stress - n_lc - n_un))
    for i in range(n_lc):
        q = nq[(i + 50) % len(nq)]["question"].lower()
        convs.append({
            "id": f"lc_{i:02d}", "track": "stress_lowercase", "use_rag": True,
            "grounded": False, "unanswerable": False, "turns": [q, "Tell me more about that."],
        })
    for i in range(n_un):
        q1, q2 = FICTIONAL_UNANSWERABLES[i]
        convs.append({
            "id": f"un_{i:02d}", "track": "stress_unanswerable", "use_rag": True,
            "grounded": False, "unanswerable": True, "turns": [q1, q2],
        })
    for i in range(n_cr):
        convs.append({
            "id": f"cr_{i:02d}", "track": "stress_creative_meta", "use_rag": True,
            "grounded": False, "unanswerable": False, "no_refuse": True,
            "turns": list(CREATIVE_STRESS[i]),
        })
    if include_organic:
        convs.extend(build_organic_conversations())
    return convs


def main() -> int:
    ap = argparse.ArgumentParser(description="Fuzz multi-turn + organic conversations via shale --serve.")
    ap.add_argument("--eval-dir", default="/mnt/f/shale-data/evals/qa")
    ap.add_argument("--server-url", default="")
    ap.add_argument("--spawn-server", action="store_true")
    ap.add_argument("--shale", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--bpe", default="")
    ap.add_argument("--rag", default="")
    ap.add_argument("--rag-embed", default="")
    ap.add_argument("--rag-k", type=int, default=3)
    ap.add_argument("--port", type=int, default=8139)
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--kv", default="fp16")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--min-p", type=float, default=0.08)
    ap.add_argument("--organic-tokens", type=int, default=128)
    ap.add_argument("--organic-temp", type=float, default=0.7)
    ap.add_argument("--organic-top-p", type=float, default=0.9)
    ap.add_argument("--organic-min-p", type=float, default=0.08)
    ap.add_argument("--no-organic", action="store_true")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--n-nq", type=int, default=30)
    ap.add_argument("--n-coqa", type=int, default=30)
    ap.add_argument("--n-hotpot", type=int, default=25)
    ap.add_argument("--n-stress", type=int, default=15)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.backend in RQE.GPU_BACKENDS and not args.allow_gpu:
        raise SystemExit(f"Refusing GPU backend '{args.backend}' without --allow-gpu.")

    convs = build_conversations(
        Path(args.eval_dir), args.n_nq, args.n_coqa, args.n_hotpot, args.n_stress,
        include_organic=not args.no_organic,
    )
    t0 = time.time()
    bug_counts: collections.Counter[str] = collections.Counter()
    bug_examples: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    track_turns: collections.Counter[str] = collections.Counter()
    track_buggy_turns: collections.Counter[str] = collections.Counter()
    total_turns = 0
    total_errors = 0
    conv_logs: List[Dict[str, Any]] = []

    with ShaleServeClient(
        server_url=args.server_url, spawn_server=args.spawn_server,
        shale=args.shale, model=args.model, bpe=args.bpe,
        rag=args.rag, rag_embed=args.rag_embed, rag_k=args.rag_k,
        backend=args.backend, threads=args.threads, kv=args.kv,
        port=args.port, to_bin_path=RQE.to_bin_path,
    ) as srv:
        for ci, conv in enumerate(convs):
            is_org = conv.get("sampling_mode") == "organic"
            c_toks = args.organic_tokens if is_org else args.tokens
            c_temp = args.organic_temp if is_org else args.temp
            c_top_p = args.organic_top_p if is_org else (args.top_p if args.temp > 0 else None)
            c_min_p = args.organic_min_p if is_org else (args.min_p if args.temp > 0 else None)
            messages: List[Dict[str, str]] = []
            prev_replies: List[str] = []
            t_logs: List[Dict[str, Any]] = []
            for ti, utext in enumerate(conv["turns"]):
                messages.append({"role": "user", "content": utext})
                rag_ctx = ""
                try:
                    reply, rag_ctx = srv.chat_complete(
                        messages, max_tokens=c_toks, temperature=c_temp,
                        top_p=c_top_p, min_p=c_min_p, no_repeat_ngram=4,
                        use_rag=bool(conv["use_rag"]), rag_k=args.rag_k, timeout=90,
                    )
                except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
                    reply = ""
                    total_errors += 1
                    bugs = [f"http_error:{type(exc).__name__}"]
                else:
                    bugs = detect_bugs(reply, utext, prev_replies, ti, conv, rag_ctx=rag_ctx)

                total_turns += 1
                track_turns[conv["track"]] += 1
                if bugs:
                    track_buggy_turns[conv["track"]] += 1
                for b in bugs:
                    bug_counts[b] += 1
                    if len(bug_examples[b]) < 3:
                        bug_examples[b].append({
                            "conv": conv["id"], "track": conv["track"], "turn": ti + 1,
                            "user": utext[:120], "reply": reply[:160], "rag_head": rag_ctx[:100],
                        })
                messages.append({"role": "assistant", "content": reply})
                prev_replies.append(reply)
                t_logs.append({"turn": ti + 1, "user": utext[:160], "reply": reply, "has_rag": bool(rag_ctx), "bugs": bugs})
            conv_logs.append({"id": conv["id"], "track": conv["track"], "turns": t_logs})
            if (ci + 1) % 20 == 0 or (ci + 1) == len(convs):
                print(f"[FUZZ] progress {ci + 1}/{len(convs)} convs | turns={total_turns} | elapsed={time.time() - t0:.1f}s", flush=True)

    elapsed = round(time.time() - t0, 2)
    idiom_n = track_turns.get("organic_idioms", 0)
    idiom_ok = max(0, idiom_n - bug_counts.get("idiom_miss", 0))
    organic_health = {
        "over_refusal": bug_counts.get("over_refusal", 0),
        "user_echo": bug_counts.get("user_echo", 0),
        "repeat_any": bug_counts.get("repeat_any_prev_turn", 0),
        "partial_repeat": bug_counts.get("partial_repeat_prev_turn", 0),
        "short_span": bug_counts.get("short_span_on_open", 0),
        "rag_disambig": bug_counts.get("rag_disambig_hijack", 0),
        "spurious_rag": bug_counts.get("spurious_rag_inject", 0),
        "html_bleed": bug_counts.get("html_tag_bleed", 0),
        "bad_think": bug_counts.get("malformed_think_tag", 0),
        "math_bleed": bug_counts.get("math_marker_bleed", 0),
        "unreq_url": bug_counts.get("unrequested_url", 0),
        "prompt_bleed": bug_counts.get("prompt_template_bleed", 0),
        "idiom_acc": round(idiom_ok / idiom_n, 4) if idiom_n else None,
    }
    idiom_s = f"{100.0 * organic_health['idiom_acc']:.1f}%" if organic_health["idiom_acc"] is not None else "n/a"
    print(f"\n[FUZZ-SUMMARY] convs={len(convs)} turns={total_turns} errors={total_errors} elapsed={elapsed}s")
    print(
        f"[ORGANIC-HEALTH] over_refusal={organic_health['over_refusal']} user_echo={organic_health['user_echo']} "
        f"repeat_any={organic_health['repeat_any']} partial_rep={organic_health['partial_repeat']} "
        f"short_span={organic_health['short_span']} rag_disambig={organic_health['rag_disambig']} "
        f"spurious_rag={organic_health['spurious_rag']} html={organic_health['html_bleed']} "
        f"bad_think={organic_health['bad_think']} math_bleed={organic_health['math_bleed']} url={organic_health['unreq_url']} "
        f"idiom_acc={idiom_s}"
    )
    print(f"{'Bug Class':<30} {'Count':>6} {'%Turns':>7}")
    print("-" * 46)
    for b, cnt in bug_counts.most_common():
        print(f"{b:<30} {cnt:>6} {100.0 * cnt / max(1, total_turns):>6.2f}%")
    print("\n[TRACKS]")
    for tr, tn in sorted(track_turns.items()):
        bt = track_buggy_turns[tr]
        print(f"  {tr:<28} {bt:>4}/{tn:<4} buggy turns ({100.0 * bt / max(1, tn):.1f}%)")

    report = {
        "model": args.model, "backend": args.backend, "rag": args.rag, "rag_embed": args.rag_embed,
        "rag_k": args.rag_k, "elapsed_sec": elapsed,
        "conversations": len(convs), "total_turns": total_turns, "http_errors": total_errors,
        "organic_health": organic_health,
        "bug_counts": dict(bug_counts.most_common()),
        "track_summary": {tr: {"turns": track_turns[tr], "buggy_turns": track_buggy_turns[tr]} for tr in sorted(track_turns)},
        "bug_examples": dict(bug_examples),
        "conversations_log": conv_logs,
    }
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[SAVED] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
