#!/usr/bin/env python3
"""Abstain-R1 style verifiable RAG reward function for RLVR/GRPO.

Balances grounded accuracy, calibrated abstention, false-refusal penalties,
and metadata-header echo rejection without requiring an LLM judge.
"""

from __future__ import annotations

import argparse
import collections
import re
import string
from typing import Sequence, Tuple

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_REFUSAL_RE = re.compile(
    r"(provided context does not|not enough information|cannot answer|"
    r"does not mention|not mentioned in the|context doesn'?t contain|"
    r"insufficient (?:information|context)|not stated in the (?:provided )?context|"
    r"i do not have enough information|i don'?t have enough information|"
    r"no information about|unable to verify|not verifiable|cannot confirm|no record of)",
    re.IGNORECASE,
)
_HEADER_ECHO_RE = re.compile(
    r"^\s*\[(?:Wiki|Retro-SDK|Frontier-Blog|Shale Docs|Man\()[^\]]*\]\s*$",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


def _norm_text(text: str) -> str:
    s = (text or "").lower().translate(_PUNCT_TABLE)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def _token_f1(pred: str, gold: str) -> float:
    pt = _norm_text(pred).split()
    gt = _norm_text(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = collections.Counter(pt) & collections.Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec = same / len(pt)
    rec = same / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def _contains_alias(haystack: str, alias: str) -> bool:
    nh = _norm_text(haystack)
    na = _norm_text(alias)
    if not nh or not na:
        return False
    return f" {na} " in f" {nh} "


def _split_think(response: str) -> Tuple[bool, str]:
    m = _THINK_RE.search(response or "")
    if not m:
        return False, (response or "").strip()
    visible = ((response or "")[: m.start()] + (response or "")[m.end() :]).strip()
    has_valid = bool(m.group(1).strip()) and bool(visible)
    return has_valid, visible


def verify_rag_grounded(
    response: str,
    gold_aliases: Sequence[str],
    answerable: bool,
    require_think: bool = False,
) -> Tuple[float, bool, str]:
    """Return (reward, passed, tag) for a RAG response."""
    raw = response or ""
    has_valid_think, answer = _split_think(raw)
    if require_think:
        fmt_delta = 0.1 if has_valid_think else -0.1
    else:
        fmt_delta = 0.0

    is_ref = bool(_REFUSAL_RE.search(answer))
    if answerable:
        if is_ref:
            return round(-1.0 + fmt_delta, 4), False, "false_refusal"
        if _HEADER_ECHO_RE.match(answer):
            return round(-0.75 + fmt_delta, 4), False, "header_echo"
        if any(_contains_alias(answer, a) for a in gold_aliases if a and a.strip()):
            return round(1.0 + fmt_delta, 4), True, "grounded_match"
        best_f1 = max((_token_f1(answer, a) for a in gold_aliases if a and a.strip()), default=0.0)
        if best_f1 >= 0.5:
            return round(0.4 * best_f1 + fmt_delta, 4), False, "partial_f1"
        return round(-1.0 + fmt_delta, 4), False, "wrong_answer"

    if is_ref:
        return round(0.25 + fmt_delta, 4), True, "calibrated_abstain"
    return round(-1.0 + fmt_delta, 4), False, "hallucination"


def _run_self_test() -> int:
    cases = [
        ("grounded_match", "Joe Biden won the 2020 US election.", ["Joe Biden"], True, False, 1.0, True),
        ("false_refusal", "The provided context does not contain enough information.", ["Joe Biden"], True, False, -1.0, False),
        ("header_echo", "[Wiki | PlayStation 2]", ["March 2000"], True, False, -0.75, False),
        ("wrong_answer", "Donald Trump won the election.", ["Joe Biden"], True, False, -1.0, False),
        ("calibrated_abstain", "The provided context does not mention that detail.", [], False, False, 0.25, True),
        ("calibrated_abstain", "I don't have enough information to confirm that.", [], False, False, 0.25, True),
        ("hallucination", "It was released in 1998.", [], False, False, -1.0, False),
    ]
    for exp_tag, resp, aliases, answ, req_t, exp_r, exp_ok in cases:
        r, ok, tag = verify_rag_grounded(resp, aliases, answ, require_think=req_t)
        assert tag == exp_tag and ok == exp_ok and r == exp_r, (exp_tag, (r, ok, tag))
    r_ok, ok_t, tag_t = verify_rag_grounded(
        "<think>Check date in passage: November 30, 2022.</think>\nNovember 30, 2022",
        ["November 30, 2022"],
        True,
        require_think=True,
    )
    assert tag_t == "grounded_match" and ok_t and r_ok == 1.1, (r_ok, ok_t, tag_t)
    r_bad, ok_b, tag_b = verify_rag_grounded("November 30, 2022", ["November 30, 2022"], True, require_think=True)
    assert tag_b == "grounded_match" and ok_b and r_bad == 0.9, (r_bad, ok_b, tag_b)
    print("[RAG-VERIFIER] ALL 8 SELF-TEST CASES PASSED")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Abstain-R1 verifiable RAG reward verifier.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit checks")
    args = ap.parse_args()
    if args.self_test:
        return _run_self_test()
    return _run_self_test()


if __name__ == "__main__":
    raise SystemExit(main())
