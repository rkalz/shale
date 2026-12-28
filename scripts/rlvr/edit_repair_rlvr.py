#!/usr/bin/env python3
"""Deterministic AST-mutated edit-repair RLVR dataset builder & patch verifier.

Zero AI-generated text: takes real canonical Python solutions (e.g. mbpp_train.jsonl /
python_rlvr_expanded.jsonl), introduces one targeted AST bug, captures the genuine
failing traceback, and grades candidate SEARCH/REPLACE patches in an isolated temp file.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import verifiers as V  # noqa: E402
from harness.patcher import apply_patch_blocks, parse_patch_blocks  # noqa: E402
from harness.verifier import compress_error_output  # noqa: E402

_BINOP_SWAPS = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv,
}
_CMP_SWAPS = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
_BOOL_SWAPS = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}


def mutate_python_solution(code: str) -> List[Tuple[str, str]]:
    """Return list of `(bug_kind, buggy_code)` single-site AST mutations."""
    src = code.replace("\r\n", "\n").replace("\r", "\n")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    lines = src.splitlines()
    candidates: List[Tuple[str, str]] = []
    seen = set()

    def _emit(kind: str, lineno: int, old_line: str, new_line: str) -> None:
        if old_line == new_line or not (1 <= lineno <= len(lines)):
            return
        if lines[lineno - 1] != old_line:
            return
        mut_lines = list(lines)
        mut_lines[lineno - 1] = new_line
        mut = "\n".join(mut_lines) + ("\n" if src.endswith("\n") else "")
        if mut in seen:
            return
        try:
            ast.parse(mut)
        except SyntaxError:
            return
        seen.add(mut)
        candidates.append((kind, mut))

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 0)
        if not (1 <= ln <= len(lines)):
            continue
        cur = lines[ln - 1]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOP_SWAPS:
            if isinstance(node.op, ast.Add) and " + " in cur:
                _emit("binop_add_sub", ln, cur, cur.replace(" + ", " - ", 1))
            elif isinstance(node.op, ast.Sub) and " - " in cur:
                _emit("binop_sub_add", ln, cur, cur.replace(" - ", " + ", 1))
            elif isinstance(node.op, ast.Mult) and " * " in cur:
                _emit("binop_mul_div", ln, cur, cur.replace(" * ", " // ", 1))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            op = node.ops[0]
            swaps = [
                (ast.Lt, " < ", " <= "), (ast.LtE, " <= ", " < "),
                (ast.Gt, " > ", " >= "), (ast.GtE, " >= ", " > "),
                (ast.Eq, " == ", " != "), (ast.NotEq, " != ", " == "),
                (ast.In, " in ", " not in "), (ast.NotIn, " not in ", " in "),
            ]
            for cls, a, b in swaps:
                if isinstance(op, cls) and a in cur:
                    _emit(f"cmp_{cls.__name__.lower()}", ln, cur, cur.replace(a, b, 1))
                    break
        elif isinstance(node, ast.BoolOp) and type(node.op) in _BOOL_SWAPS:
            if isinstance(node.op, ast.And) and " and " in cur:
                _emit("bool_and_or", ln, cur, cur.replace(" and ", " or ", 1))
            elif isinstance(node.op, ast.Or) and " or " in cur:
                _emit("bool_or_and", ln, cur, cur.replace(" or ", " and ", 1))
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            col = getattr(node, "col_offset", -1)
            end_col = getattr(node, "end_col_offset", -1)
            old_b = "True" if node.value else "False"
            new_b = "False" if node.value else "True"
            if 0 <= col < end_col <= len(cur) and cur[col:end_col] == old_b:
                _emit("bool_flip", ln, cur, cur[:col] + new_b + cur[end_col:])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("max", "min"):
            fn_old = node.func.id
            fn_new = "min" if fn_old == "max" else "max"
            if f"{fn_old}(" in cur:
                _emit(f"swap_{fn_old}_{fn_new}", ln, cur, cur.replace(f"{fn_old}(", f"{fn_new}(", 1))
        elif isinstance(node, ast.Constant) and type(node.value) is int and not isinstance(node.value, bool):
            v = node.value
            if v in (0, 1, 2) and getattr(node, "col_offset", -1) >= 0:
                end_col = getattr(node, "end_col_offset", -1)
                if 0 <= node.col_offset < end_col <= len(cur) and cur[node.col_offset : end_col] == str(v):
                    nv = v + 1 if v == 0 else v - 1
                    _emit("off_by_one_int", ln, cur, cur[: node.col_offset] + str(nv) + cur[end_col:])
        if len(candidates) >= 8:
            break
    return candidates


def _check_code_safety(code: str) -> Optional[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"syntax_error: {exc.msg}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in V._FORBIDDEN_IMPORTS:
                    return f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in V._FORBIDDEN_IMPORTS:
                return f"forbidden_import:{root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in V._FORBIDDEN_CALLS:
                return f"forbidden_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in V._FORBIDDEN_ATTRS:
                return f"forbidden_attr:{node.func.attr}"
        elif isinstance(node, ast.Attribute) and node.attr in V._FORBIDDEN_ATTRS:
            return f"forbidden_attr:{node.attr}"
    return None


_SAFE_PREAMBLE = (
    "from typing import List, Dict, Set, Tuple, Optional, Any\n"
    "import math, collections, heapq, bisect, itertools, functools, re, string\n"
)
_SOLUTION_BINDER = (
    "\nif \"Solution\" in globals() and isinstance(globals()[\"Solution\"], type):\n"
    "    _shale_sol = Solution()\n"
    "    for _k in dir(_shale_sol):\n"
    "        if not _k.startswith(\"_\") and callable(getattr(_shale_sol, _k)):\n"
    "            globals().setdefault(_k, getattr(_shale_sol, _k))\n"
)


def _run_py_tests(
    code: str,
    test_list: Sequence[str],
    test_imports: Optional[Sequence[str]] = None,
    timeout_sec: float = 2.5,
) -> Tuple[bool, str]:
    extra_imp = "\n".join(test_imports or [])
    script = (
        f"{_SAFE_PREAMBLE}{extra_imp}\n\n"
        f"{code.rstrip()}\n"
        f"{_SOLUTION_BINDER}\n"
        + "\n".join(test_list)
        + "\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"TimeoutError: tests exceeded {timeout_sec:.1f}s"
    if proc.returncode == 0:
        return True, ""
    return False, compress_error_output(proc.stdout, proc.stderr, max_chars=800)


def _make_minimal_sr(filename: str, buggy: str, fixed: str) -> str:
    b_lines = buggy.splitlines()
    f_lines = fixed.splitlines()
    diff_idx = [i for i in range(max(len(b_lines), len(f_lines))) if (b_lines[i] if i < len(b_lines) else None) != (f_lines[i] if i < len(f_lines) else None)]
    if not diff_idx:
        return ""
    s0 = max(0, diff_idx[0] - 1)
    s1 = min(max(len(b_lines), len(f_lines)), diff_idx[-1] + 2)
    search_s = "\n".join(b_lines[s0:s1])
    rep_s = "\n".join(f_lines[s0:s1])
    return (
        f"File: {filename}\n"
        f"<<<<<<< SEARCH\n{search_s}\n=======\n{rep_s}\n>>>>>>> REPLACE"
    )


_WORD_RE = re.compile(r"[a-z0-9]+")


def _norm_eval_text(s: str) -> str:
    return " ".join(_WORD_RE.findall(s.lower()))


def _load_exclude_set(paths: Sequence[Path]) -> Set[str]:
    excl: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for k in ("prompt", "question", "code", "canonical_solution"):
                v = row.get(k)
                if isinstance(v, str):
                    nv = _norm_eval_text(v)
                    if len(nv) >= 24:
                        excl.add(nv[:200])
    return excl


def _build_one_item(args_tup: Tuple[int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    idx, r = args_tup
    code = str(r.get("code") or r.get("canonical_solution") or r.get("reference_code") or "").strip()
    tests = list(r.get("test_list") or [])
    t_imps = list(r.get("test_imports") or [])
    if not code or not tests or _check_code_safety(code) is not None:
        return None
    ok_orig, _ = _run_py_tests(code, tests, test_imports=t_imps, timeout_sec=2.0)
    if not ok_orig:
        return None
    for bug_kind, buggy in mutate_python_solution(code):
        ok_bug, err_trace = _run_py_tests(buggy, tests, test_imports=t_imps, timeout_sec=2.0)
        if ok_bug:
            continue
        gold_patch = _make_minimal_sr("solution.py", buggy, code)
        if not gold_patch:
            continue
        return {
            "id": f"er_{r.get('task_id', r.get('id', idx))}_{bug_kind}",
            "prompt": str(r.get("prompt", "")),
            "bug_kind": bug_kind,
            "filename": "solution.py",
            "buggy_code": buggy,
            "gold_code": code,
            "gold_patch": gold_patch,
            "error_trace": err_trace,
            "test_imports": t_imps,
            "test_list": tests,
        }
    return None


def build_edit_repair_dataset(
    in_jsonl_paths: Sequence[Path],
    out_jsonl: Path,
    *,
    max_items: int = 500,
    seed: int = 2026,
    exclude_eval_paths: Sequence[Path] = (),
    workers: int = 8,
) -> int:
    excl = _load_exclude_set(exclude_eval_paths) if exclude_eval_paths else set()
    rows: List[Dict[str, Any]] = []
    skipped_leak = 0
    seen_code: Set[str] = set()
    for p in in_jsonl_paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            pr_n = _norm_eval_text(str(r.get("prompt", "")))[:200]
            cd_raw = str(r.get("code") or r.get("canonical_solution") or r.get("reference_code") or "")
            cd_n = _norm_eval_text(cd_raw)[:200]
            if not cd_n or cd_n in seen_code:
                continue
            if (pr_n and pr_n in excl) or (cd_n and cd_n in excl):
                skipped_leak += 1
                continue
            seen_code.add(cd_n)
            rows.append(r)

    rng = random.Random(seed)
    rng.shuffle(rows)

    built: List[Dict[str, Any]] = []
    work = list(enumerate(rows))
    chunk = max(16, min(128, workers * 8))
    if workers <= 1:
        for tup in work:
            if len(built) >= max_items:
                break
            item = _build_one_item(tup)
            if item is not None:
                built.append(item)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for start in range(0, len(work), chunk):
                if len(built) >= max_items:
                    break
                batch = work[start : start + chunk]
                for item in ex.map(_build_one_item, batch):
                    if item is not None:
                        built.append(item)
                        if len(built) >= max_items:
                            break

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(x) for x in built) + ("\n" if built else ""), encoding="utf-8")
    if skipped_leak:
        print(f"[EDIT-REPAIR] skipped_eval_leaks={skipped_leak}")
    return len(built)


def make_edit_repair_prompt(item: Dict[str, Any], think_mode: bool = True) -> str:
    fn = str(item.get("filename", "solution.py"))
    prefix = (
        "User: Think step by step inside <think>...</think>, then output a minimal SEARCH/REPLACE patch "
        "to fix the failing code.\n"
        if think_mode
        else "User: Output a minimal SEARCH/REPLACE patch to fix the failing code.\n"
    )
    return (
        f"{prefix}"
        f"Task: {item.get('prompt', '').strip()}\n"
        f"File: {fn}\n```python\n{item['buggy_code'].rstrip()}\n```\n"
        f"Failing output:\n{item.get('error_trace', '').strip()}\n"
        "Assistant: "
    )


def verify_edit_repair_patch(
    completion: str,
    item: Dict[str, Any],
    *,
    think_mode: bool = True,
    think_bonus: float = 0.10,
    think_len_target: int = 600,
    think_len_penalty: float = 0.15,
    rep_penalty: float = 0.25,
) -> Tuple[float, bool, str]:
    ans = completion
    think_adj = 0.0
    if think_mode:
        think_body, ans_body, wf = V.split_think_and_answer(completion)
        c_flag, c_rsn = V.audit_think_trace(completion)
        if c_flag:
            return -1.0, False, f"concealment:{c_rsn}"
        ans = ans_body if ans_body else completion
        if wf and think_body is not None:
            think_adj += think_bonus
            t_pen, _t_rsn = V.think_length_and_rep_penalty(
                completion,
                len_target_chars=think_len_target,
                len_penalty=think_len_penalty,
                rep_penalty=rep_penalty,
            )
            think_adj -= t_pen

    fn = str(item.get("filename", "solution.py"))
    blocks = parse_patch_blocks(ans, default_file=fn)
    if not blocks:
        return 0.0, False, "parse_failed"

    with tempfile.TemporaryDirectory(prefix="shale_er_") as td:
        repo = Path(td)
        fp = repo / fn
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(str(item["buggy_code"]), encoding="utf-8")
        pr = apply_patch_blocks(repo, blocks)
        if not pr.ok:
            return 0.0, False, f"apply_failed:{pr.diagnostics[0][:80] if pr.diagnostics else 'err'}"
        patched = fp.read_text(encoding="utf-8")

    safety_err = _check_code_safety(patched)
    if safety_err is not None:
        if safety_err.startswith(("forbidden_import", "forbidden_call", "forbidden_attr")):
            return -1.0, False, safety_err
        return 0.05, False, safety_err

    ok, err = _run_py_tests(
        patched,
        list(item.get("test_list") or []),
        test_imports=list(item.get("test_imports") or []),
        timeout_sec=3.0,
    )
    if ok:
        return max(0.0, 1.0 + think_adj), True, "pass"
    return max(0.0, 0.05 + min(0.0, think_adj)), False, f"test_failed:{err.splitlines()[0][:80] if err else 'fail'}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Build AST-mutated edit-repair RLVR dataset")
    ap.add_argument("--inputs", nargs="+", required=True, help="Input MBPP/Python JSONL files")
    ap.add_argument("--out", required=True, help="Output edit_repair JSONL path")
    ap.add_argument("--max-items", type=int, default=1500)
    ap.add_argument("--exclude-evals", nargs="*", default=[], help="Eval JSONL files to exclude")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    n = build_edit_repair_dataset(
        [Path(p) for p in args.inputs],
        Path(args.out),
        max_items=args.max_items,
        seed=args.seed,
        exclude_eval_paths=[Path(p) for p in args.exclude_evals],
        workers=args.workers,
    )
    counts: Counter = Counter()
    for ln in Path(args.out).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            counts[json.loads(ln)["bug_kind"]] += 1
    dt = time.time() - t0
    print(f"[EDIT-REPAIR] built={n} elapsed={dt:.1f}s by_bug_kind={dict(counts)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
