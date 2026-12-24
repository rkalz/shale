#!/usr/bin/env python3
"""Deterministic RLVR verifiers, group-relative advantage normalization, and TSV escaping."""

from __future__ import annotations

import ast
import math
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from typing import Iterable, List, Optional, Sequence, Tuple

_FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http",
    "requests", "ftplib", "ssl", "ctypes", "multiprocessing", "threading",
    "pathlib", "glob", "tempfile", "signal", "resource", "webbrowser",
    "importlib", "builtins", "inspect", "gc",
}

_FORBIDDEN_CALLS = {
    "open", "exec", "eval", "__import__", "compile", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
}


def escape_tsv(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def unescape_tsv(s: str) -> str:
    out: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            nxt = s[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
                continue
            if nxt == "t":
                out.append("\t")
                i += 2
                continue
            if nxt == "r":
                out.append("\r")
                i += 2
                continue
            if nxt == "\\":
                out.append("\\")
                i += 2
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_numeric(raw: str) -> Optional[float]:
    s = raw.strip()
    if not s:
        return None
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    s = s.rstrip(".,;:!?)")
    s = s.lstrip("(")
    if not s:
        return None
    # Handle plain fractions like 3/4 or -5/2
    m_frac = re.fullmatch(r"([+-]?\d+)\s*/\s*(\d+)", s)
    if m_frac:
        num = int(m_frac.group(1))
        den = int(m_frac.group(2))
        if den == 0:
            return None
        return float(Fraction(num, den))
    try:
        val = float(s)
        if math.isfinite(val):
            return val
    except ValueError:
        pass
    return None


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract final numeric answer from model completion.

    Priority:
      1. #### <num>
      2. \\boxed{<num>}
      3. "final answer is <num>" / "the answer is <num>" / "answer: <num>"
      4. Last number appearing in the text
    """
    if not text:
        return None

    m = re.findall(r"####\s*([+-]?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)", text)
    if m:
        return m[-1].replace(",", "").replace("$", "").strip()

    m = re.findall(r"\\boxed\{\s*([^}]+)\s*\}", text)
    if m:
        val = _parse_numeric(m[-1])
        if val is not None:
            return m[-1].replace(",", "").replace("$", "").strip()

    m = re.findall(
        r"(?:final answer|the answer|answer)\s*(?:is|:|=)\s*([+-]?\$?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return m[-1].replace(",", "").replace("$", "").strip()

    nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?", text)
    if nums:
        return nums[-1].replace(",", "").strip()
    return None


def verify_gsm8k(
    completion: str,
    gold_number: str,
    format_bonus: float = 0.0,
    tol: float = 1e-4,
) -> Tuple[float, Optional[str], bool]:
    """Returns (reward, extracted_str, is_correct)."""
    gold_val = _parse_numeric(gold_number)
    extracted = extract_gsm8k_answer(completion)
    if gold_val is None or extracted is None:
        return 0.0, extracted, False
    pred_val = _parse_numeric(extracted)
    if pred_val is None:
        return 0.0, extracted, False

    correct = math.isclose(pred_val, gold_val, rel_tol=tol, abs_tol=tol)
    reward = 1.0 if correct else 0.0
    if format_bonus > 0.0 and ("####" in completion or "\\boxed{" in completion):
        reward += format_bonus
    return reward, extracted, correct


def extract_python_code(completion: str) -> str:
    """Extract Python code block if fenced, otherwise return stripped text."""
    if not completion:
        return ""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", completion, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # If fence opened without closing, take everything after fence
    m2 = re.search(r"```(?:python|py)?\s*\n(.*)$", completion, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return completion.strip()


def check_safe_ast(code: str) -> Tuple[bool, str]:
    """Static AST safety check: parses syntax and rejects unsafe imports/calls."""
    if not code or not code.strip():
        return False, "empty"
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax_error: {e.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"forbidden_call: {node.func.id}"
    return True, "ok"


def verify_python_mbpp(
    completion: str,
    test_imports: Optional[Sequence[str]],
    test_list: Sequence[str],
    timeout_sec: float = 3.0,
    partial_credit: bool = False,
) -> Tuple[float, bool, str]:
    """Verify Python completion against MBPP unit-test asserts in an isolated subprocess.

    Returns (reward, all_passed, status_reason).
    """
    code = extract_python_code(completion)
    safe, reason = check_safe_ast(code)
    if not safe:
        return 0.0, False, reason

    imports_src = "\n".join(test_imports or [])
    if partial_credit:
        test_lines = [
            "_shale_pass = 0",
            f"_shale_total = {len(test_list)}",
        ]
        for t in test_list:
            test_lines.append("try:")
            test_lines.append(f"    {t}")
            test_lines.append("    _shale_pass += 1")
            test_lines.append("except Exception:")
            test_lines.append("    pass")
        test_lines.append("print(f'__SHALE_PASS__={_shale_pass}/{_shale_total}')")
        test_lines.append("raise SystemExit(0 if _shale_pass == _shale_total else 1)")
        tests_src = "\n".join(test_lines)
    else:
        tests_src = "\n".join(test_list)

    script = f"{imports_src}\n\n{code}\n\n{tests_src}\n"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tf:
            tf.write(script)
            tmp_path = tf.name

        env = {"PYTHONHASHSEED": "0"}
        if os.name == "nt" and "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            text=True,
            env=env,
        )
        if proc.returncode == 0:
            return 1.0, True, "pass"
        if partial_credit:
            m = re.search(r"__SHALE_PASS__=(\d+)/(\d+)", proc.stdout or "")
            if m:
                passed = int(m.group(1))
                total = max(1, int(m.group(2)))
                return passed / total, False, f"partial_{passed}/{total}"
        err_tail = (proc.stderr or "").strip().splitlines()
        msg = err_tail[-1][:120] if err_tail else f"exit_{proc.returncode}"
        return 0.0, False, msg
    except subprocess.TimeoutExpired:
        return 0.0, False, "timeout"
    except Exception as e:
        return 0.0, False, f"runner_error: {e}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def compute_group_advantages(
    rewards: Iterable[float],
    eps: float = 1e-6,
    min_std: float = 1e-5,
) -> Tuple[List[float], bool]:
    """Compute GRPO group-normalized advantages A_i = (r_i - mean) / (std + eps).

    Returns (advantages, has_variance). Zero-variance groups return zeros and False.
    """
    rs = [float(r) for r in rewards]
    n = len(rs)
    if n < 2:
        return [0.0] * n, False
    mean = sum(rs) / n
    var = sum((r - mean) ** 2 for r in rs) / n
    std = math.sqrt(var)
    if std < min_std:
        return [0.0] * n, False
    advs = [(r - mean) / (std + eps) for r in rs]
    return advs, True
