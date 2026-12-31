#!/usr/bin/env python3
"""Multi-turn conversation bug fuzzer using a resident CPU `shale --serve`.

Generates 100 simulated multi-turn conversations across 4 tracks (NQ-Open RAG
follow-ups + topic pivots, CoQA 5-turn grounded dialogue, HotpotQA distractor
explanation, and procedural stress prompts) and flags 14 general bug classes.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import run_qa_eval as RQE  # noqa: E402
from _eval_lib.serve_client import detect_wsl_gateway  # noqa: E402

ROLE_ECHO_RE = re.compile(r"(?:^|\n|\s)(?:User|Assistant|Question)\s*:", re.IGNORECASE)
HEADER_ECHO_RE = re.compile(r"^\s*\[(?:Wiki|Retro-SDK|Frontier-Blog|Shale Docs|Man\()[^\]]*\]\s*$", re.IGNORECASE)
CONF_BLEED_RE = re.compile(r"\bconfidence\s*:\s*\d+%", re.IGNORECASE)
THINK_BLEED_RE = re.compile(r"</?think>", re.IGNORECASE)
FORUM_RE = re.compile(r"(?:reputation to ask|marked as duplicate|\bupvote\b|\bdownvote\b|accepted answer)", re.IGNORECASE)
PERSONA_RE = re.compile(r"\b(?:professional writer|blogger|former colleague|speaker for various|podcast)\b", re.IGNORECASE)
MOJIBAKE_RE = re.compile(r"[A-Za-z][^\x00-\x7F\u2013\u2014\u2018\u2019\u201c\u201d\u00b0][A-Za-z]")
OPEN_Q_RE = re.compile(r"(?:tell me more|explain|more detail|anything else|summarize|in one sentence)", re.IGNORECASE)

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
    ("Hello!", "Who are you?", "What have we talked about in this conversation?"),
    ("Compose a short haiku about snow.", "Who are you?", "Summarize our chat."),
    ("Write me a quick poem about coffee.", "What are you?", "What did I ask first?"),
    ("Thanks for the help!", "Tell me a joke.", "Summarize our conversation."),
    ("Good morning!", "Draft a limerick about clouds.", "What have we talked about in this conversation?"),
]


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 90) -> Dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_health(base_url: str, timeout_sec: float = 45.0) -> None:
    deadline = time.time() + timeout_sec
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        try:
            d = http_json(f"{base_url}/health", timeout=5)
            if d.get("status") == "ok" or d.get("ok"):
                return
        except Exception as exc:
            last_err = exc
        time.sleep(0.5)
    raise RuntimeError(f"Server did not become healthy at {base_url}: {last_err}")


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
    if prev_replies:
        nprev = RQE.norm_ans(prev_replies[-1])
        if ntxt and nprev and ntxt == nprev:
            bugs.append("repeat_prev_turn")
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
    if spec.get("pivot_turn") == turn_idx and prev_replies:
        if any(ntxt and ntxt == RQE.norm_ans(pr) for pr in prev_replies):
            bugs.append("topic_pivot_stuck")
    return bugs


def build_conversations(eval_dir: Path, n_nq: int, n_coqa: int, n_hotpot: int, n_stress: int) -> List[Dict[str, Any]]:
    nq = RQE.load_jsonl(eval_dir / "nq_open_val_200.jsonl")
    coqa = RQE.load_jsonl(eval_dir / "coqa_multiturn_val_150.jsonl")
    hp = RQE.load_jsonl(eval_dir / "hotpot_distractor_val_150.jsonl")

    convs: List[Dict[str, Any]] = []
    # Track A: NQ-Open multi-turn with follow-up + topic pivot (RAG on)
    for i in range(min(n_nq, len(nq), 100)):
        pivot_q = nq[(i + 100) % len(nq)]["question"]
        convs.append({
            "id": f"nq_{i:02d}",
            "track": "nq_multiturn",
            "use_rag": True,
            "grounded": False,
            "unanswerable": False,
            "pivot_turn": 2,
            "turns": [nq[i]["question"], FOLLOWUPS[i % len(FOLLOWUPS)], pivot_q],
        })

    # Track B: CoQA 5-turn grounded dialogue (RAG off)
    for i, c in enumerate(coqa[:n_coqa]):
        tlist = [f"Context: {c['story']}\nQuestion: {c['turns'][0]['question']}"]
        tlist.extend(t["question"] for t in c["turns"][1:])
        convs.append({
            "id": f"coqa_{i:02d}",
            "track": "coqa_multiturn",
            "use_rag": False,
            "grounded": True,
            "unanswerable": False,
            "turns": tlist,
        })

    # Track C: HotpotQA distractor + follow-up explanation (RAG off)
    for i, h in enumerate(hp[:n_hotpot]):
        convs.append({
            "id": f"hp_{i:02d}",
            "track": "hotpot_distractor",
            "use_rag": False,
            "grounded": True,
            "unanswerable": False,
            "turns": [f"Context: {h['context']}\nQuestion: {h['question']}", "Can you explain your answer in one sentence?"],
        })

    # Track D: Stress (lowercase entity, fictional unanswerables, creative/meta)
    n_lc = min(5, max(0, n_stress // 3))
    n_un = min(len(FICTIONAL_UNANSWERABLES), max(0, (n_stress - n_lc) // 2))
    n_cr = min(len(CREATIVE_STRESS), max(0, n_stress - n_lc - n_un))
    for i in range(n_lc):
        q = nq[(i + 50) % len(nq)]["question"].lower()
        convs.append({
            "id": f"lc_{i:02d}",
            "track": "stress_lowercase",
            "use_rag": True,
            "grounded": False,
            "unanswerable": False,
            "turns": [q, "Tell me more about that."],
        })
    for i in range(n_un):
        q1, q2 = FICTIONAL_UNANSWERABLES[i]
        convs.append({
            "id": f"un_{i:02d}",
            "track": "stress_unanswerable",
            "use_rag": True,
            "grounded": False,
            "unanswerable": True,
            "turns": [q1, q2],
        })
    for i in range(n_cr):
        convs.append({
            "id": f"cr_{i:02d}",
            "track": "stress_creative_meta",
            "use_rag": True,
            "grounded": False,
            "unanswerable": False,
            "turns": list(CREATIVE_STRESS[i]),
        })
    return convs


def main() -> int:
    ap = argparse.ArgumentParser(description="Fuzz 100 simulated multi-turn conversations via shale --serve.")
    ap.add_argument("--eval-dir", default="/mnt/f/shale-data/evals/qa")
    ap.add_argument("--server-url", default="")
    ap.add_argument("--spawn-server", action="store_true")
    ap.add_argument("--shale", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--bpe", default="")
    ap.add_argument("--rag", default="")
    ap.add_argument("--rag-k", type=int, default=2)
    ap.add_argument("--port", type=int, default=8139)
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--kv", default="fp16")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--n-nq", type=int, default=30)
    ap.add_argument("--n-coqa", type=int, default=30)
    ap.add_argument("--n-hotpot", type=int, default=25)
    ap.add_argument("--n-stress", type=int, default=15)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.backend in RQE.GPU_BACKENDS and not args.allow_gpu:
        raise SystemExit(f"Refusing GPU backend '{args.backend}' without --allow-gpu.")

    base_url = args.server_url.rstrip("/") if args.server_url else f"http://127.0.0.1:{args.port}"
    proc: Optional[subprocess.Popen[str]] = None
    try:
        if args.spawn_server:
            if not (args.shale and args.model and args.bpe):
                raise SystemExit("--shale, --model, and --bpe are required with --spawn-server.")
            is_win_exe = args.shale.lower().endswith(".exe")
            bind_host = "0.0.0.0" if is_win_exe else "127.0.0.1"
            conn_host = detect_wsl_gateway() if is_win_exe else "127.0.0.1"
            base_url = f"http://{conn_host}:{args.port}"
            repo_cwd = str(Path(__file__).resolve().parents[2]) if is_win_exe else None
            cmd = [
                args.shale, "--serve",
                RQE.to_bin_path(args.model, is_win_exe),
                RQE.to_bin_path(args.bpe, is_win_exe),
                "--host", bind_host,
                "--port", str(args.port),
                "--backend", args.backend,
                "--threads", str(args.threads),
                "--kv", args.kv,
            ]
            if args.rag:
                cmd += ["--rag", RQE.to_bin_path(args.rag, is_win_exe), "--rag-k", str(args.rag_k)]
            proc = subprocess.Popen(cmd, cwd=repo_cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            try:
                wait_for_health(base_url, timeout_sec=120.0)
            except Exception:
                err_txt = ""
                if proc.poll() is not None and proc.stderr is not None:
                    err_txt = proc.stderr.read() or ""
                if err_txt.strip():
                    print(f"[FUZZ-SERVER-STDERR]\n{err_txt.strip()}", file=sys.stderr, flush=True)
                raise

        convs = build_conversations(Path(args.eval_dir), args.n_nq, args.n_coqa, args.n_hotpot, args.n_stress)
        t0 = time.time()
        bug_counts: collections.Counter[str] = collections.Counter()
        bug_examples: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        track_turns: collections.Counter[str] = collections.Counter()
        track_buggy_turns: collections.Counter[str] = collections.Counter()
        total_turns = 0
        total_errors = 0
        conv_logs: List[Dict[str, Any]] = []

        for ci, conv in enumerate(convs):
            messages: List[Dict[str, str]] = []
            prev_replies: List[str] = []
            t_logs: List[Dict[str, Any]] = []
            for ti, utext in enumerate(conv["turns"]):
                messages.append({"role": "user", "content": utext})
                payload = {
                    "messages": messages,
                    "max_tokens": args.tokens,
                    "temperature": args.temp,
                    "no_repeat_ngram": 4,
                    "use_rag": conv["use_rag"],
                    "rag_k": args.rag_k,
                }
                try:
                    resp = http_json(f"{base_url}/v1/chat/completions", payload=payload, timeout=90)
                    reply = str(resp["choices"][0]["message"]["content"])
                except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as exc:
                    reply = ""
                    total_errors += 1
                    bugs = [f"http_error:{type(exc).__name__}"]
                else:
                    bugs = detect_bugs(reply, utext, prev_replies, ti, conv)

                total_turns += 1
                track_turns[conv["track"]] += 1
                if bugs:
                    track_buggy_turns[conv["track"]] += 1
                for b in bugs:
                    bug_counts[b] += 1
                    if len(bug_examples[b]) < 3:
                        bug_examples[b].append({
                            "conv": conv["id"], "track": conv["track"], "turn": ti + 1,
                            "user": utext[:120], "reply": reply[:160],
                        })
                messages.append({"role": "assistant", "content": reply})
                prev_replies.append(reply)
                t_logs.append({"turn": ti + 1, "user": utext[:160], "reply": reply, "bugs": bugs})
            conv_logs.append({"id": conv["id"], "track": conv["track"], "turns": t_logs})
            if (ci + 1) % 20 == 0 or (ci + 1) == len(convs):
                print(f"[FUZZ] progress {ci + 1}/{len(convs)} convs | turns={total_turns} | elapsed={time.time() - t0:.1f}s", flush=True)

        elapsed = round(time.time() - t0, 2)
        print(f"\n[FUZZ-SUMMARY] convs={len(convs)} turns={total_turns} errors={total_errors} elapsed={elapsed}s")
        print(f"{'Bug Class':<30} {'Count':>6} {'%Turns':>7}")
        print("-" * 46)
        for b, cnt in bug_counts.most_common():
            print(f"{b:<30} {cnt:>6} {100.0 * cnt / max(1, total_turns):>6.2f}%")
        print("\n[TRACKS]")
        for tr, tn in sorted(track_turns.items()):
            bt = track_buggy_turns[tr]
            print(f"  {tr:<24} {bt:>4}/{tn:<4} buggy turns ({100.0 * bt / max(1, tn):.1f}%)")

        report = {
            "model": args.model, "backend": args.backend, "elapsed_sec": elapsed,
            "conversations": len(convs), "total_turns": total_turns, "http_errors": total_errors,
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
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
