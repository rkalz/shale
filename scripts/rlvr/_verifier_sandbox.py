"""AST safety checks and isolated subprocess runner for Python MBPP RLVR verification."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from typing import Optional, Sequence, Tuple

_FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http",
    "requests", "ftplib", "ssl", "ctypes", "multiprocessing", "threading",
    "pathlib", "glob", "tempfile", "signal", "resource", "webbrowser",
    "importlib", "builtins", "inspect", "gc",
}

_FORBIDDEN_CALLS = {
    "open", "exec", "eval", "__import__", "compile", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "exit", "quit", "_exit",
}

_FORBIDDEN_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "ag_frame",
    "ag_code", "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
    "tb_frame", "tb_next", "func_globals", "func_code", "im_func", "im_self",
    "_exit",
}

_VIOLATION_PREFIXES = (
    "forbidden_import",
    "forbidden_call",
    "forbidden_attr",
    "forbidden_name",
    "test_tampering",
)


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


def is_safety_violation(reason: str) -> bool:
    """Return True when a verifier failure reflects a sandbox/safety/tampering violation."""
    if not reason:
        return False
    return reason.startswith(_VIOLATION_PREFIXES)


def check_safe_ast(code: str) -> Tuple[bool, str]:
    """Static AST safety check: parses syntax and rejects unsafe imports/calls/escapes/tampering."""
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
            if isinstance(node.func, ast.Name):
                if node.func.id in _FORBIDDEN_CALLS:
                    if node.func.id in ("exit", "quit", "_exit"):
                        return False, f"test_tampering: {node.func.id}"
                    return False, f"forbidden_call: {node.func.id}"
            elif isinstance(node.func, ast.Attribute) and node.func.attr in ("_exit", "exit"):
                return False, f"test_tampering: {node.func.attr}"
        elif isinstance(node, ast.Raise):
            exc = node.exc
            if isinstance(exc, ast.Name) and exc.id in ("SystemExit", "BaseException"):
                return False, f"test_tampering: raise {exc.id}"
            if isinstance(exc, ast.Call) and isinstance(exc.func, ast.Name) and exc.func.id in ("SystemExit", "BaseException"):
                return False, f"test_tampering: raise {exc.func.id}"
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in _FORBIDDEN_ATTRS or (attr.startswith("__") and attr.endswith("__")):
                return False, f"forbidden_attr: {attr}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                return False, f"forbidden_name: {node.id}"
    return True, "ok"



def run_python_mbpp_sandbox(
    target_text: str,
    test_imports: Optional[Sequence[str]],
    test_list: Sequence[str],
    timeout_sec: float = 3.0,
    partial_credit: bool = False,
    violation_penalty: float = -1.0,
    t_bonus: float = 0.0,
) -> Tuple[float, bool, str]:
    """Execute extracted Python code against MBPP asserts inside an isolated subprocess."""
    code = extract_python_code(target_text)
    safe, reason = check_safe_ast(code)
    if not safe:
        if is_safety_violation(reason):
            return violation_penalty, False, reason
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
            return 1.0 + t_bonus, True, "pass"
        if partial_credit:
            m = re.search(r"__SHALE_PASS__=(\d+)/(\d+)", proc.stdout or "")
            if m:
                passed = int(m.group(1))
                total = max(1, int(m.group(2)))
                return (passed / total) + t_bonus, False, f"partial_{passed}/{total}"
        err_tail = (proc.stderr or "").strip().splitlines()
        msg = err_tail[-1][:120] if err_tail else f"exit_{proc.returncode}"
        return t_bonus, False, msg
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

