#!/usr/bin/env python3
"""Audit Wave 18 RLVR prompt pools for formatting, AST validity, balance, and eval leaks."""

from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_WORD_RE = re.compile(r"[a-z0-9]+")
_CALC_RE = re.compile(r"<<[0-9+\-*/().\s=]+>>")
_HTML_BLEED_RE = re.compile(r"<(?:div|span|ul|li|a\s+href|section)\b", re.IGNORECASE)
_FENCED_RE = re.compile(r"```[\s\S]*?```")
_PERSONA_RE = re.compile(
    r"\b(?:professional writer|blogger|former colleague|i(?:'m| am) a (?:beginner|student|developer)|my day job)\b",
    re.IGNORECASE,
)


def _norm_words(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def load_eval_leaks(eval_dir: Path) -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    exact: Set[str] = set()
    shingles: Set[Tuple[str, ...]] = set()
    if not eval_dir.exists():
        return exact, shingles
    for jp in sorted(eval_dir.rglob("*.jsonl")):
        with jp.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                for k in ("prompt", "question", "question_stem", "problem", "goal"):
                    v = row.get(k)
                    if isinstance(v, str) and v.strip():
                        ws = _norm_words(v)
                        nt = " ".join(ws)
                        if len(nt) >= 16:
                            exact.add(nt)
                        for i in range(0, max(0, len(ws) - 15), 4):
                            shingles.add(tuple(ws[i : i + 16]))
    return exact, shingles


def is_leak(text: str, exact: Set[str], shingles: Set[Tuple[str, ...]]) -> bool:
    ws = _norm_words(text)
    if not ws:
        return False
    if " ".join(ws) in exact:
        return True
    for i in range(0, max(0, len(ws) - 15), 4):
        if tuple(ws[i : i + 16]) in shingles:
            return True
    return False


def audit_pool_file(path: Path, exact: Set[str], shingles: Set[Tuple[str, ...]]) -> Dict[str, Any]:
    rows = 0
    bad_json = 0
    empty_prompt = 0
    dup_prompts = 0
    eot_hits = 0
    calc_hits = 0
    html_hits = 0
    persona_hits = 0
    leak_hits = 0
    py_syntax_bad = 0
    missing_tests = 0
    missing_ans = 0
    ans_true = 0
    ans_false = 0
    lengths: List[int] = []
    seen_p: Set[str] = set()
    sources: collections.Counter[str] = collections.Counter()
    name_low = path.name.lower()

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ls = ln.strip()
            if not ls:
                continue
            try:
                obj = json.loads(ls)
            except json.JSONDecodeError:
                bad_json += 1
                continue
            if not isinstance(obj, dict):
                bad_json += 1
                continue
            rows += 1
            p = str(obj.get("prompt", obj.get("question", obj.get("claim", "")))).strip()
            if not p:
                empty_prompt += 1
                continue
            lengths.append(len(p))
            np = " ".join(_norm_words(p))
            if np in seen_p:
                dup_prompts += 1
            else:
                seen_p.add(np)
            if "<|endoftext|>" in p:
                eot_hits += 1
            if _CALC_RE.search(p):
                calc_hits += 1
            if _HTML_BLEED_RE.search(_FENCED_RE.sub("", p)):
                html_hits += 1
            if _PERSONA_RE.search(p):
                persona_hits += 1
            if is_leak(p, exact, shingles):
                leak_hits += 1
            if "source" in obj:
                sources[str(obj.get("source"))] += 1
            if "answerable" in obj:
                if obj["answerable"] is True:
                    ans_true += 1
                elif obj["answerable"] is False:
                    ans_false += 1
            if "python" in name_low or "mbpp" in name_low or "edit_repair" in name_low:
                tests = obj.get("test_list") or obj.get("tests") or obj.get("asserts")
                if "mbpp" in name_low and not tests:
                    missing_tests += 1
                ref = obj.get("reference_code") or obj.get("solution")
                if isinstance(ref, str) and ref.strip():
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", SyntaxWarning)
                            ast.parse(ref)
                    except SyntaxError:
                        py_syntax_bad += 1
            if "math" in name_low or "gsm8k" in name_low:
                if (
                    obj.get("answer") is None
                    and obj.get("gold") is None
                    and obj.get("final_answer") is None
                    and obj.get("gold_number") is None
                    and obj.get("answer_text") is None
                ):
                    missing_ans += 1

    lengths.sort()
    p50 = lengths[len(lengths) // 2] if lengths else 0
    p95 = lengths[int(len(lengths) * 0.95)] if lengths else 0
    pmax = lengths[-1] if lengths else 0
    return {
        "file": path.name,
        "rows": rows,
        "bad_json": bad_json,
        "empty_prompt": empty_prompt,
        "dup_prompts": dup_prompts,
        "len_p50": p50,
        "len_p95": p95,
        "len_max": pmax,
        "eot_hits": eot_hits,
        "calc_hits": calc_hits,
        "html_hits": html_hits,
        "persona_hits": persona_hits,
        "eval_leaks": leak_hits,
        "py_syntax_bad": py_syntax_bad,
        "missing_tests": missing_tests,
        "missing_ans": missing_ans,
        "answerable_true": ans_true,
        "answerable_false": ans_false,
        "top_sources": sources.most_common(5),
    }


def scrub_pool_leaks(path: Path, exact: Set[str], shingles: Set[Tuple[str, ...]]) -> int:
    """Atomically drop rows whose prompt matches the eval leak index; return dropped count."""
    tmp = path.with_name(path.name + ".scrub.tmp")
    dropped = 0
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fin, tmp.open("w", encoding="utf-8", newline="\n") as fout:
            for ln in fin:
                ls = ln.strip()
                if not ls:
                    continue
                try:
                    obj = json.loads(ls)
                except json.JSONDecodeError:
                    dropped += 1
                    continue
                if not isinstance(obj, dict):
                    dropped += 1
                    continue
                p = str(obj.get("prompt", obj.get("question", obj.get("claim", "")))).strip()
                if p and is_leak(p, exact, shingles):
                    dropped += 1
                    continue
                fout.write(ls + "\n")
            fout.flush()
            os.fsync(fout.fileno())
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dropped


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Audit RLVR JSONL prompt pools for defects and eval leaks.")
    ap.add_argument("--rlvr-dir", default="/mnt/f/shale-data/rlvr")
    ap.add_argument("--eval-dir", default="/mnt/f/shale-data/evals")
    ap.add_argument("--scrub-leaks", action="store_true", help="Atomically drop rows overlapping eval_dir")
    ap.add_argument("--out", default="/mnt/f/shale-data/evals/results/w18_rlvr_pool_audit.json")
    args = ap.parse_args(argv)

    t0 = time.time()
    exact, shingles = load_eval_leaks(Path(args.eval_dir))
    print(f"[RLVR-AUDIT] Leak index: exact={len(exact):,} shingles={len(shingles):,}", flush=True)
    rdir = Path(args.rlvr_dir)
    if args.scrub_leaks:
        total_drop = 0
        for jp in sorted(rdir.glob("*.jsonl")):
            st0 = audit_pool_file(jp, exact, shingles)
            if st0["eval_leaks"] > 0:
                d = scrub_pool_leaks(jp, exact, shingles)
                total_drop += d
                print(f"[RLVR-SCRUB] {jp.name}: dropped {d} overlapping row(s)", flush=True)
        print(f"[RLVR-SCRUB] Total dropped across pools: {total_drop}", flush=True)
    results = []
    for jp in sorted(rdir.glob("*.jsonl")):
        st = audit_pool_file(jp, exact, shingles)
        results.append(st)
        print(
            f"  {st['file']:<32} rows={st['rows']:>5} bad={st['bad_json']} empty={st['empty_prompt']} "
            f"dup={st['dup_prompts']:>4} p50/p95={st['len_p50']}/{st['len_p95']} "
            f"eot={st['eot_hits']} calc={st['calc_hits']} html={st['html_hits']} "
            f"leaks={st['eval_leaks']} py_bad={st['py_syntax_bad']} miss_ans={st['missing_ans']} "
            f"ans={st['answerable_true']}/{st['answerable_false']}",
            flush=True,
        )
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "pools": results,
    }
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {op} ({report['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
