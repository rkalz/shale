#!/usr/bin/env python3
"""Deterministic Tier-2 verifiers: IFEval (all 25 constraint IDs), MATH-500, EvalPlus, NIAH-2048."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rlvr"))
import verifiers as V  # noqa: E402

_EVAL_DIR = str(Path(__file__).resolve().parent)
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)
from _eval_lib.tier2_ifeval import (  # noqa: E402, F401
    _ABBREV_RE,
    _check_relation,
    _count_english_capital_words,
    _split_paragraphs,
    _split_sentences,
    _split_words,
    _strip_json_fences,
    verify_ifeval_instruction,
    verify_ifeval_prompt,
)
# ---------------------------------------------------------------------------
# 2. MATH-500 nested \boxed{} extractor & equivalence verifier
# ---------------------------------------------------------------------------

def extract_math_boxed(text: str) -> Optional[str]:
    """Extract the last \\boxed{...} expression handling arbitrarily nested braces."""
    if not text:
        return None
    marker = "\\boxed{"
    last_val: Optional[str] = None
    pos = 0
    while True:
        idx = text.find(marker, pos)
        if idx < 0:
            break
        start = idx + len(marker)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            last_val = text[start : i - 1].strip()
            pos = i
        else:
            break
    if last_val is not None:
        return last_val
    # Fallback: #### <ans>
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    return None


def _normalize_latex(s: str) -> str:
    t = (s or "").strip()
    if t.startswith("$") and t.endswith("$") and len(t) >= 2:
        t = t[1:-1].strip()
    t = t.replace("\\left", "").replace("\\right", "")
    t = t.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    t = t.replace("\\$", "").replace("$", "").replace("%", "")
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", t)
    t = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", t)
    t = t.replace("−", "-").replace("×", "*").replace("·", "*").replace("÷", "/")
    t = t.replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    t = t.replace(",", "")
    t = re.sub(r"\s+", "", t)
    t = t.rstrip(".")
    return t


def _eval_simple_latex_num(s: str) -> Optional[Fraction | float]:
    t = _normalize_latex(s)
    if not t:
        return None
    # Exact integer/decimal
    if re.fullmatch(r"[+-]?\d+", t):
        return Fraction(int(t), 1)
    if re.fullmatch(r"[+-]?\d*\.\d+", t):
        try:
            return Fraction(t)
        except Exception:
            return float(t)
    # Plain fraction a/b
    m_f = re.fullmatch(r"([+-]?\d+)/([+-]?\d+)", t)
    if m_f and int(m_f.group(2)) != 0:
        return Fraction(int(m_f.group(1)), int(m_f.group(2)))
    # \frac{a}{b}
    m_lf = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}", t)
    if m_lf and int(m_lf.group(3)) != 0:
        sign = -1 if m_lf.group(1) == "-" else 1
        return sign * Fraction(int(m_lf.group(2)), int(m_lf.group(3)))
    # Simple k\sqrt{n} or \sqrt{n} or \frac{a\sqrt{b}}{c}
    m_sq = re.fullmatch(r"([+-]?\d*)\\sqrt\{(\d+)\}", t)
    if m_sq:
        coef = int(m_sq.group(1)) if m_sq.group(1) not in ("", "+", "-") else (-1 if m_sq.group(1) == "-" else 1)
        return coef * math.sqrt(int(m_sq.group(2)))
    m_fsq = re.fullmatch(r"([+-]?)\\frac\{([+-]?\d*)\\sqrt\{(\d+)\}\}\{([+-]?\d+)\}", t)
    if m_fsq and int(m_fsq.group(4)) != 0:
        sign = -1 if m_fsq.group(1) == "-" else 1
        cs = m_fsq.group(2)
        coef = int(cs) if cs not in ("", "+", "-") else (-1 if cs == "-" else 1)
        return sign * (coef * math.sqrt(int(m_fsq.group(3)))) / int(m_fsq.group(4))
    return None


def verify_math_answer(completion: str, gold: str, tol: float = 1e-6, think_mode: bool = False) -> Tuple[float, Optional[str], bool]:
    """Verify MATH-500 completion against gold answer string."""
    target = completion
    if think_mode:
        target = V.split_think_and_answer(completion)[1]
        if not target.strip():
            return 0.0, None, False
    ext = extract_math_boxed(target)
    if ext is None:
        # Try last number fallback only if gold is purely numeric
        if _eval_simple_latex_num(gold) is not None:
            ext = V.extract_gsm8k_answer(target)
    if ext is None:
        return 0.0, None, False

    ne = _normalize_latex(ext)
    ng = _normalize_latex(gold)
    if ne == ng:
        return 1.0, ext, True

    ve = _eval_simple_latex_num(ext)
    vg = _eval_simple_latex_num(gold)
    if ve is not None and vg is not None:
        if isinstance(ve, Fraction) and isinstance(vg, Fraction):
            ok = (ve == vg)
        else:
            ok = math.isclose(float(ve), float(vg), rel_tol=tol, abs_tol=tol)
        return (1.0 if ok else 0.0), ext, ok

    # Optional SymPy fallback if installed
    try:
        import sympy as sp  # type: ignore

        def _to_sym(x: str):
            y = _normalize_latex(x)
            y = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", y)
            y = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", y)
            y = y.replace("\\pi", "pi").replace("^", "**")
            return sp.sympify(y)

        diff = sp.simplify(_to_sym(ext) - _to_sym(gold))
        if diff == 0:
            return 1.0, ext, True
    except Exception:
        pass

    return 0.0, ext, False


# ---------------------------------------------------------------------------
# 3. EvalPlus (HumanEval+ / MBPP+) sandboxed verifier
# ---------------------------------------------------------------------------

_EVALPLUS_NP_SHIM = """
import math as _shale_math
class _ShaleNPShim:
    float32 = float
    float64 = float
    class ndarray(list):
        pass
    @staticmethod
    def allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            if len(a) != len(b):
                return False
            return all(_ShaleNPShim.allclose(x, y, rtol=rtol, atol=atol, equal_nan=equal_nan) for x, y in zip(a, b))
        try:
            fa, fb = float(a), float(b)
        except Exception:
            return a == b
        if _shale_math.isnan(fa) and _shale_math.isnan(fb):
            return bool(equal_nan)
        return _shale_math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)
np = _ShaleNPShim()
"""


def verify_evalplus_python(
    prompt: str,
    completion: str,
    entry_point: str,
    test_code: str,
    timeout_sec: float = 5.0,
    is_humaneval: bool = True,
    think_mode: bool = False,
) -> Tuple[float, bool, str]:
    """Run HumanEval+ or MBPP+ unit tests in an isolated `python -I` subprocess."""
    target = completion
    if think_mode:
        target = V.split_think_and_answer(completion)[1]
        if not target.strip():
            return 0.0, False, "empty_after_think"
    code = V.extract_python_code(target)
    if not code.strip():
        return 0.0, False, "empty"

    if is_humaneval:
        # If completion already repeats `def entry_point`, use it; otherwise append to prompt stub
        if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", code, flags=re.MULTILINE):
            full_prog = f"{prompt}\n{code}\n" if "import " in prompt and "import " not in code else code
            if "from typing" in prompt and "from typing" not in full_prog:
                full_prog = f"{prompt}\n{code}\n"
        else:
            # Preserve existing indentation (e.g. canonical_solution starts with 4 spaces);
            # split_think_and_answer() strips leading whitespace on line 1, so re-indent line 1
            # if subsequent non-empty lines are indented deeper.
            raw_lines = target.splitlines() if "```" not in target else code.splitlines()
            non_empty = [ln for ln in raw_lines if ln.strip()]
            first_indent = len(non_empty[0]) - len(non_empty[0].lstrip(" \t")) if non_empty else 0
            rest_indents = [len(ln) - len(ln.lstrip(" \t")) for ln in non_empty[1:]]
            if first_indent == 0 and rest_indents and min(rest_indents) >= 4:
                body = "\n".join(
                    (("    " + ln) if (idx == 0 and ln.strip()) else ln)
                    for idx, ln in enumerate(raw_lines)
                )
            elif first_indent > 0:
                body = "\n".join(raw_lines)
            else:
                body = "\n".join(("    " + ln if ln.strip() else "") for ln in raw_lines)
            full_prog = f"{prompt}{body}\n"
    else:
        full_prog = code

    safe, reason = V.check_safe_ast(full_prog)
    if not safe:
        return 0.0, False, reason

    # Replace `import numpy as np` in EvalPlus harnesses with pure-Python shim if numpy is unavailable
    harness_src = test_code
    if "import numpy as np" in harness_src:
        harness_src = harness_src.replace(
            "import numpy as np",
            "try:\n    import numpy as np\nexcept ImportError:\n" + "\n".join("    " + ln for ln in _EVALPLUS_NP_SHIM.strip().splitlines()),
        )

    if is_humaneval and f"check({entry_point})" not in harness_src and "def check(" in harness_src:
        harness = f"{harness_src}\n\ncheck({entry_point})\n"
    else:
        harness = harness_src

    script = f"{full_prog}\n\n{harness}\n"
    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tf:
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
        err_tail = (proc.stderr or "").strip().splitlines()
        msg = err_tail[-1][:140] if err_tail else f"exit_{proc.returncode}"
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


# ---------------------------------------------------------------------------
# 4. NIAH-2048 passkey verifier
# ---------------------------------------------------------------------------

def verify_niah_passkey(completion: str, passkey: str) -> Tuple[float, Optional[str], bool]:
    gold = str(passkey).strip()
    if not completion or not gold:
        return 0.0, None, False
    # Exact match of passkey digits bounded by non-digits
    if re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", completion):
        return 1.0, gold, True
    nums = re.findall(r"\b\d{4,8}\b", completion)
    return 0.0, (nums[0] if nums else None), False
