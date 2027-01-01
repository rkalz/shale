#!/usr/bin/env python3
"""Pre-training SFT / ORPO dataset linter for Shale.

Auto-detects `.jsonl` vs legacy `\\n\\n`-delimited `.txt` files and checks:
  1. Structural validity (non-empty fields, no orphaned Context:/Question:).
  2. Zero unclosed triple-backtick code fences.
  3. Zero literal `<|endoftext|>` inside prompt/response/chosen/rejected.
  4. Zero leftover GSM8K calculator tags (`<<...>>`).
  5. Answerable vs. abstention ratio on `Context:`/`Question:` items.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ABS_MARKERS = (
    "not mention",
    "not stated",
    "cannot answer",
    "cannot determine",
    "not in the provided",
    "not provide enough",
    "insufficient",
    "does not contain",
)
CALC_RE = re.compile(r"<<[0-9+\-*/().\s=]+>>")
CONF_REQ_RE = re.compile(
    r"\b(?:confidence|certainty|how sure|how confident|probability|uncertain|calibration)\b",
    re.IGNORECASE,
)
CONF_SUFFIX_RE = re.compile(r"(?:\s*\n+\s*|\s+)Confidence:\s*\d{1,3}%\s*$", re.IGNORECASE)
FORUM_META_RE = re.compile(
    r"(?:don'?t have (?:enough |the )?reputation|"
    r"reputation to (?:comment|post|upvote|vote)|"
    r"not sure (?:my|if the) title is|"
    r"sorry if this is a (?:stupid|basic|duplicate) question|"
    r"(?:marked|closed|closing|flagged) as (?:a )?duplicate|"
    r"\b(?:up|down)vot(?:e|ed|es|ing)\b|"
    r"\baccepted answer\b|"
    r"\baccept (?:my|this|the) answer\b|"
    r"\bflag this (?:post|question|answer)\b|"
    r"closed as off[- ]topic|"
    r"please upvote|thanks in advance|edit:\s*thanks for|"
    r"belongs on (?:superuser|serverfault|meta)|"
    r"off[- ]topic for stack\s*(?:overflow|exchange)|"
    r"\bstack\s*(?:overflow|exchange) (?:community|moderators?|policy)\b)",
    re.IGNORECASE,
)
PROMPT_HAS_OPTS_RE = re.compile(r"(?:\boptions?:|(?:\(|^|\n|\s)[A-E][\)\.])", re.IGNORECASE)
AI_BOILERPLATE_RE = re.compile(
    r"(?:\b(?:as|i(?:'m| am)) an? (?:ai|artificial intelligence) (?:language model|assistant)\b|"
    r"\bas a large language model\b|\bas an artificial intelligence,)",
    re.IGNORECASE,
)
PERSONA_LEAK_RE = re.compile(
    r"\b(?:professional writer|blogger|former colleague|speaker for various|podcast|"
    r"i(?:'m| am) a (?:beginner|student|developer|software engineer|programmer|freelancer|teacher|hobbyist)(?:\s+in)?|"
    r"i(?:'ve| have) been (?:learning|studying|working (?:on|with|as))\b[^.\n]{0,40}\bfor\b|"
    r"my day job)\b",
    re.IGNORECASE,
)
HTML_ASK_RE = re.compile(r"\b(?:html|css|dom|webpage|markup|href|div|navbar|tag)\b", re.IGNORECASE)
HTML_TAG_BLEED_RE = re.compile(r"<(?:div|span|ul|li|a\s+href|section)\b", re.IGNORECASE)
MALFORMED_THINK_RE = re.compile(r"</?thought>", re.IGNORECASE)
FENCED_BLOCK_RE = re.compile(r"```[\s\S]*?```")


def _has_html_tag_bleed(prompt: str, response: str) -> bool:
    if HTML_ASK_RE.search(prompt or ""):
        return False
    return bool(HTML_TAG_BLEED_RE.search(FENCED_BLOCK_RE.sub("", response or "")))
RESP_MC_LEAK_RE = re.compile(
    r"(?:^\s*(?:option\s+[A-E]\.?|[A-E]\)|answer:\s*[A-E]\.?)\s*$|\brefers to option\s+[A-E]\b|\bthe correct answer is option\s+[A-E]\b)",
    re.IGNORECASE,
)


def _is_trunc_opener(response: str) -> bool:
    t = (response or "").strip()
    if not t or "\n" in t or len(t) > 140 or "```" in t or "####" in t or "{" in t:
        return False
    return (t.endswith(":") and len(t.split()) <= 24) or (t.endswith(",") and len(t.split()) <= 4)


def _has_mc_leak(prompt: str, response: str) -> bool:
    return bool(not PROMPT_HAS_OPTS_RE.search(prompt) and RESP_MC_LEAK_RE.search(response))
WORD_RE = re.compile(r"[a-z0-9]+")
FENCE = "```"
EOT_LIT = "<|endoftext|>"


def _norm_words(text: str) -> List[str]:
    return WORD_RE.findall((text or "").lower())


def _load_eval_leaks(eval_dir: Path | None) -> tuple[set[str], set[tuple[str, ...]]]:
    exact: set[str] = set()
    shingles: set[tuple[str, ...]] = set()
    if not eval_dir or not eval_dir.exists():
        return exact, shingles

    def _add(val: str) -> None:
        ws = _norm_words(val)
        if not ws:
            return
        nt = " ".join(ws)
        if len(nt) >= 16:
            exact.add(nt)
        if len(ws) >= 16:
            for i in range(0, len(ws) - 15, 4):
                shingles.add(tuple(ws[i : i + 16]))

    for jp in sorted(eval_dir.rglob("*.jsonl")):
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
                        _add(v)
                turns = row.get("turns")
                if isinstance(turns, list):
                    for t in turns:
                        if isinstance(t, dict) and isinstance(t.get("question"), str):
                            _add(t["question"])
    return exact, shingles


def _is_leak(text: str, exact: set[str], shingles: set[tuple[str, ...]]) -> bool:
    if not exact and not shingles:
        return False
    ws = _norm_words(text)
    if not ws:
        return False
    if " ".join(ws) in exact:
        return True
    if len(ws) >= 16:
        for i in range(0, len(ws) - 15, 4):
            if tuple(ws[i : i + 16]) in shingles:
                return True
    return False


def _has_conf_bleed(prompt: str, text: str) -> bool:
    return bool(not CONF_REQ_RE.search(prompt) and CONF_SUFFIX_RE.search(text))


def _has_unclosed_think(text: str) -> bool:
    return text.count("<think>") != text.count("</think>")


def _is_ctx_q(prompt: str) -> bool:
    return "Context:" in prompt and "Question:" in prompt


def _is_orphaned_ctx_q(prompt: str) -> bool:
    return ("Context:" in prompt) and ("Question:" not in prompt)


def _is_abstention(text: str) -> bool:
    tl = text.lower()
    return any(m in tl for m in ABS_MARKERS)


def _format_messages_prompt(msgs: List[Dict[str, str]]) -> Tuple[str, str]:
    last_asst = -1
    for i in range(len(msgs) - 1, -1, -1):
        if str(msgs[i].get("role", "")) == "assistant":
            last_asst = i
            break
    if last_asst <= 0:
        return "", ""
    sys_parts = [str(m.get("content", "")) for m in msgs[:last_asst] if str(m.get("role", "")) == "system"]
    sys_txt = "\n".join(s for s in sys_parts if s)
    p_lines: List[str] = []
    sys_used = False
    for m in msgs[:last_asst]:
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "system":
            continue
        if role == "assistant":
            p_lines.append(f"Assistant: {content}\n")
        else:
            if not sys_used and sys_txt:
                p_lines.append(f"User: {sys_txt}\n{content}\n")
                sys_used = True
            else:
                p_lines.append(f"User: {content}\n")
    if not sys_used and sys_txt:
        p_lines.append(f"User: {sys_txt}\n")
    p_lines.append("Assistant: ")
    return "".join(p_lines), str(msgs[last_asst].get("content", ""))


def _load_sft_records(path: Path) -> Tuple[str, List[Tuple[str, str]], int]:
    raw = path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    stripped = raw.lstrip()
    is_jsonl = path.suffix.lower() == ".jsonl" or stripped.startswith("{")
    recs: List[Tuple[str, str]] = []
    bad = 0
    if is_jsonl:
        for line in raw.split("\n"):
            ls = line.strip()
            if not ls:
                continue
            try:
                obj = json.loads(ls)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(obj, dict):
                bad += 1
                continue
            if isinstance(obj.get("messages"), list):
                p, r = _format_messages_prompt(obj["messages"])
            else:
                p = str(obj.get("prompt", ""))
                r = str(obj.get("response", obj.get("completion", obj.get("output", ""))))
            if not p.strip() or not r.strip():
                bad += 1
                continue
            recs.append((p, r))
        return "jsonl", recs, bad

    for blk in raw.split("\n\n"):
        bs = blk.strip()
        if not bs:
            continue
        idx = bs.find("\nAssistant:")
        if idx >= 0:
            p = bs[: idx + 11]
            r = bs[idx + 11 :].lstrip(" ")
        else:
            idx2 = bs.find("Assistant:")
            if idx2 < 0:
                bad += 1
                continue
            p = bs[: idx2 + 10]
            r = bs[idx2 + 10 :].lstrip(" ")
        if not p.strip() or not r.strip():
            bad += 1
            continue
        recs.append((p, r))
    return "txt", recs, bad


def _load_orpo_records(path: Path) -> Tuple[str, List[Tuple[str, str, str]], int]:
    raw = path.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    stripped = raw.lstrip()
    is_jsonl = path.suffix.lower() == ".jsonl" or stripped.startswith("{")
    recs: List[Tuple[str, str, str]] = []
    bad = 0
    if is_jsonl:
        for line in raw.split("\n"):
            ls = line.strip()
            if not ls:
                continue
            try:
                obj = json.loads(ls)
            except json.JSONDecodeError:
                bad += 1
                continue
            p = str(obj.get("prompt", ""))
            w = str(obj.get("chosen", ""))
            l = str(obj.get("rejected", ""))
            if not p.strip() or not w.strip() or not l.strip():
                bad += 1
                continue
            recs.append((p, w, l))
        return "jsonl", recs, bad

    for blk in raw.split("\n\n"):
        bs = blk.strip()
        if not bs:
            continue
        ic = bs.find("\nChosen:")
        ir = bs.find("\nRejected:", ic + 8) if ic >= 0 else -1
        if ic < 0 or ir < 0:
            bad += 1
            continue
        p = bs[:ic]
        w = bs[ic + 8 : ir].lstrip(" ")
        l = bs[ir + 10 :].lstrip(" ")
        if not p.strip() or not w.strip() or not l.strip():
            bad += 1
            continue
        recs.append((p, w, l))
    return "txt", recs, bad


def lint_sft(
    path: Path,
    min_rag_ans_pct: float,
    eval_leaks: tuple[set[str], set[tuple[str, ...]]] = (set(), set()),
) -> bool:
    fmt, recs, bad = _load_sft_records(path)
    odd_fences = 0
    eot_hits = 0
    calc_hits = 0
    orphan_ctx = 0
    ctx_total = 0
    ctx_ans = 0
    conf_bleed = 0
    unclosed_think = 0
    forum_meta = 0
    trunc_opener = 0
    mc_leak = 0
    ai_boilerplate = 0
    persona_leak = 0
    html_bleed = 0
    bad_think = 0
    leak_hits = 0
    exact, shingles = eval_leaks
    for p, r in recs:
        full = f"{p}\n{r}"
        if full.count(FENCE) % 2 == 1:
            odd_fences += 1
        if EOT_LIT in p or EOT_LIT in r:
            eot_hits += 1
        if CALC_RE.search(p) or CALC_RE.search(r):
            calc_hits += 1
        if _is_orphaned_ctx_q(p):
            orphan_ctx += 1
        if _is_ctx_q(p):
            ctx_total += 1
            if not _is_abstention(r):
                ctx_ans += 1
        if _has_conf_bleed(p, r):
            conf_bleed += 1
        if _has_unclosed_think(r):
            unclosed_think += 1
        if FORUM_META_RE.search(r):
            forum_meta += 1
        if _is_trunc_opener(r):
            trunc_opener += 1
        if _has_mc_leak(p, r):
            mc_leak += 1
        if AI_BOILERPLATE_RE.search(r):
            ai_boilerplate += 1
        if PERSONA_LEAK_RE.search(r):
            persona_leak += 1
        if _has_html_tag_bleed(p, r):
            html_bleed += 1
        if MALFORMED_THINK_RE.search(r):
            bad_think += 1
        if _is_leak(p, exact, shingles):
            leak_hits += 1
    ans_pct = (100.0 * ctx_ans / ctx_total) if ctx_total else 100.0
    ok = (
        len(recs) > 0 and bad == 0 and odd_fences == 0 and eot_hits == 0 and calc_hits == 0
        and orphan_ctx == 0 and conf_bleed == 0 and unclosed_think == 0 and forum_meta == 0
        and trunc_opener == 0 and mc_leak == 0 and ai_boilerplate == 0 and persona_leak == 0
        and html_bleed == 0 and bad_think == 0 and leak_hits == 0
        and (ctx_total < 20 or ans_pct >= min_rag_ans_pct)
    )
    print(
        f"[LINT-SFT] {'PASS' if ok else 'FAIL'} | {path.name} ({fmt}) | records={len(recs):,} bad={bad} "
        f"odd_fences={odd_fences} eot_lit={eot_hits} calc_tags={calc_hits} orphan_ctx={orphan_ctx} "
        f"conf_bleed={conf_bleed} unclosed_think={unclosed_think} forum_meta={forum_meta} "
        f"trunc_opener={trunc_opener} mc_leak={mc_leak} ai_bp={ai_boilerplate} persona_leak={persona_leak} "
        f"html_bleed={html_bleed} bad_think={bad_think} leaks={leak_hits} rag_ctx={ctx_total:,} (ans={ans_pct:.1f}%)"
    )
    return ok


def lint_orpo(
    path: Path,
    min_rag_ans_pct: float,
    eval_leaks: tuple[set[str], set[tuple[str, ...]]] = (set(), set()),
) -> bool:
    fmt, recs, bad = _load_orpo_records(path)
    odd_fences = 0
    eot_hits = 0
    calc_hits = 0
    orphan_ctx = 0
    ctx_total = 0
    ctx_ans = 0
    conf_bleed = 0
    unclosed_think = 0
    forum_meta = 0
    trunc_opener = 0
    mc_leak = 0
    ai_boilerplate = 0
    persona_leak = 0
    html_bleed = 0
    bad_think = 0
    leak_hits = 0
    exact, shingles = eval_leaks
    for p, w, l in recs:
        full = f"{p}\n{w}\n{l}"
        if full.count(FENCE) % 2 == 1:
            odd_fences += 1
        if EOT_LIT in p or EOT_LIT in w or EOT_LIT in l:
            eot_hits += 1
        if CALC_RE.search(p) or CALC_RE.search(w) or CALC_RE.search(l):
            calc_hits += 1
        if _is_orphaned_ctx_q(p):
            orphan_ctx += 1
        if _is_ctx_q(p):
            ctx_total += 1
            if not _is_abstention(w):
                ctx_ans += 1
        if _has_conf_bleed(p, w) or _has_conf_bleed(p, l):
            conf_bleed += 1
        if _has_unclosed_think(w):
            unclosed_think += 1
        if FORUM_META_RE.search(w):
            forum_meta += 1
        if _is_trunc_opener(w):
            trunc_opener += 1
        if _has_mc_leak(p, w):
            mc_leak += 1
        if AI_BOILERPLATE_RE.search(w):
            ai_boilerplate += 1
        if PERSONA_LEAK_RE.search(w):
            persona_leak += 1
        if _has_html_tag_bleed(p, w):
            html_bleed += 1
        if MALFORMED_THINK_RE.search(w):
            bad_think += 1
        if _is_leak(p, exact, shingles):
            leak_hits += 1
    ans_pct = (100.0 * ctx_ans / ctx_total) if ctx_total else 100.0
    ok = (
        len(recs) > 0 and bad == 0 and odd_fences == 0 and eot_hits == 0 and calc_hits == 0
        and orphan_ctx == 0 and conf_bleed == 0 and unclosed_think == 0 and forum_meta == 0
        and trunc_opener == 0 and mc_leak == 0 and ai_boilerplate == 0 and persona_leak == 0
        and html_bleed == 0 and bad_think == 0 and leak_hits == 0
        and (ctx_total < 20 or ans_pct >= min_rag_ans_pct)
    )
    print(
        f"[LINT-ORPO] {'PASS' if ok else 'FAIL'} | {path.name} ({fmt}) | pairs={len(recs):,} bad={bad} "
        f"odd_fences={odd_fences} eot_lit={eot_hits} calc_tags={calc_hits} orphan_ctx={orphan_ctx} "
        f"conf_bleed={conf_bleed} unclosed_think={unclosed_think} forum_meta={forum_meta} "
        f"trunc_opener={trunc_opener} mc_leak={mc_leak} ai_bp={ai_boilerplate} persona_leak={persona_leak} "
        f"html_bleed={html_bleed} bad_think={bad_think} leaks={leak_hits} rag_ctx={ctx_total:,} (ans={ans_pct:.1f}%)"
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Lint Shale SFT/ORPO datasets (txt or jsonl)")
    ap.add_argument("--sft", action="append", default=[], help="SFT dataset path (repeatable)")
    ap.add_argument("--orpo", action="append", default=[], help="ORPO dataset path (repeatable)")
    ap.add_argument("--min-rag-ans-pct", type=float, default=70.0)
    ap.add_argument("--eval-dir", default="", help="Optional eval dir for exact + 16-word shingle leak scan")
    args = ap.parse_args()
    if not args.sft and not args.orpo:
        ap.error("Provide at least one --sft or --orpo file.")
    eval_leaks = _load_eval_leaks(Path(args.eval_dir)) if args.eval_dir else (set(), set())
    if args.eval_dir:
        print(f"[LINT-LEAK-INDEX] exact={len(eval_leaks[0]):,} shingles={len(eval_leaks[1]):,} from {args.eval_dir}")
    ok = True
    for sp in args.sft:
        if not lint_sft(Path(sp), args.min_rag_ans_pct, eval_leaks):
            ok = False
    for op in args.orpo:
        if not lint_orpo(Path(op), args.min_rag_ans_pct, eval_leaks):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
