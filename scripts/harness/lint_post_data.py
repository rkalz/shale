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
FENCE = "```"
EOT_LIT = "<|endoftext|>"


def _is_ctx_q(prompt: str) -> bool:
    return "Context:" in prompt and "Question:" in prompt


def _is_orphaned_ctx_q(prompt: str) -> bool:
    has_c = "Context:" in prompt
    has_q = "Question:" in prompt
    return has_c != has_q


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


def lint_sft(path: Path, min_rag_ans_pct: float) -> bool:
    fmt, recs, bad = _load_sft_records(path)
    odd_fences = 0
    eot_hits = 0
    calc_hits = 0
    orphan_ctx = 0
    ctx_total = 0
    ctx_ans = 0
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
    ans_pct = (100.0 * ctx_ans / ctx_total) if ctx_total else 100.0
    ok = (
        len(recs) > 0
        and bad == 0
        and odd_fences == 0
        and eot_hits == 0
        and calc_hits == 0
        and orphan_ctx == 0
        and (ctx_total < 20 or ans_pct >= min_rag_ans_pct)
    )
    print(
        f"[LINT-SFT] {'PASS' if ok else 'FAIL'} | {path.name} ({fmt}) | records={len(recs):,} bad={bad} "
        f"odd_fences={odd_fences} eot_lit={eot_hits} calc_tags={calc_hits} orphan_ctx={orphan_ctx} "
        f"rag_ctx={ctx_total:,} (ans={ans_pct:.1f}%)"
    )
    return ok


def lint_orpo(path: Path, min_rag_ans_pct: float) -> bool:
    fmt, recs, bad = _load_orpo_records(path)
    odd_fences = 0
    eot_hits = 0
    calc_hits = 0
    orphan_ctx = 0
    ctx_total = 0
    ctx_ans = 0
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
    ans_pct = (100.0 * ctx_ans / ctx_total) if ctx_total else 100.0
    ok = (
        len(recs) > 0
        and bad == 0
        and odd_fences == 0
        and eot_hits == 0
        and calc_hits == 0
        and orphan_ctx == 0
        and (ctx_total < 20 or ans_pct >= min_rag_ans_pct)
    )
    print(
        f"[LINT-ORPO] {'PASS' if ok else 'FAIL'} | {path.name} ({fmt}) | pairs={len(recs):,} bad={bad} "
        f"odd_fences={odd_fences} eot_lit={eot_hits} calc_tags={calc_hits} orphan_ctx={orphan_ctx} "
        f"rag_ctx={ctx_total:,} (ans={ans_pct:.1f}%)"
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description="Lint Shale SFT/ORPO datasets (txt or jsonl)")
    ap.add_argument("--sft", action="append", default=[], help="SFT dataset path (repeatable)")
    ap.add_argument("--orpo", action="append", default=[], help="ORPO dataset path (repeatable)")
    ap.add_argument("--min-rag-ans-pct", type=float, default=70.0)
    args = ap.parse_args()
    if not args.sft and not args.orpo:
        ap.error("Provide at least one --sft or --orpo file.")
    ok = True
    for sp in args.sft:
        if not lint_sft(Path(sp), args.min_rag_ans_pct):
            ok = False
    for op in args.orpo:
        if not lint_orpo(Path(op), args.min_rag_ans_pct):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
