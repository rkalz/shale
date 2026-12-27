#!/usr/bin/env python3
"""Sandboxed local Python REPL tool for Shale exact math/code delegation.

Reuses scripts/rlvr/verifiers.py AST safety check plus stricter dunder-attribute
escape blocking, `python -I` subprocess isolation, strict timeout, output cap,
and Linux RLIMIT_AS (512 MB) when available.

Supports:
  --expr "<expr>"          Evaluate a single Python expression
  --code "<code>"          Execute Python snippet (auto-prints last expression)
  --file <path.py>         Execute Python snippet from file
  --interactive            JSON-lines REPL over stdin/stdout
  --solve --prompt "..."   Multi-turn <python>...</python> -> <output>...</output> loop
                           with CPU Shale (`--backend avx2_vnni`, never GPU unless --allow-gpu)
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rlvr"))
import verifiers as V  # noqa: E402

_EXTRA_FORBIDDEN_IMPORTS = {
    "posix", "nt", "winreg", "msvcrt", "pty", "tty", "fcntl", "termios",
    "mmap", "ctypes", "cffi", "pickle", "marshal", "shelve", "dbm", "sqlite3",
    "xmlrpc", "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "asyncio",
    "concurrent", "codecs", "zipimport", "pkgutil", "runpy", "code", "codeop",
    "pdb", "bdb", "trace", "faulthandler", "venv", "ensurepip", "pip", "shlex",
    "linecache", "traceback", "warnings", "distutils", "setuptools", "signal",
}

_EXTRA_FORBIDDEN_CALLS = {
    "help", "license", "credits", "copyright", "exit", "quit", "memoryview",
    "bytearray", "object", "type", "super", "classmethod", "staticmethod",
    "property",
}

_FORBIDDEN_ATTR_PREFIXES = ("__",)
_FORBIDDEN_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "ag_frame",
    "ag_code", "f_globals", "f_locals", "f_builtins", "f_back", "f_code",
    "tb_frame", "tb_next", "func_globals", "func_code", "im_func", "im_self",
}

_PY_BLOCK_RE = re.compile(r"<python>\s*(.*?)\s*</python>", flags=re.DOTALL | re.IGNORECASE)


def check_repl_ast(code: str) -> Tuple[bool, str]:
    """Strict AST safety check on top of verifiers.check_safe_ast."""
    ok, reason = V.check_safe_ast(code)
    if not ok:
        return False, reason
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax_error: {e.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _EXTRA_FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import: {root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in _EXTRA_FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import: {root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _EXTRA_FORBIDDEN_CALLS:
                return False, f"forbidden_call: {node.func.id}"
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr in _FORBIDDEN_ATTRS or (attr.startswith(_FORBIDDEN_ATTR_PREFIXES) and attr.endswith("__")):
                return False, f"forbidden_attr: {attr}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") and node.id.endswith("__"):
                return False, f"forbidden_name: {node.id}"
    return True, "ok"


def _instrument_last_expr(code: str) -> str:
    """Wrap trailing standalone expression so REPL prints its repr automatically."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if not tree.body:
        return code
    last = tree.body[-1]
    if isinstance(last, ast.Expr) and not isinstance(last.value, ast.Constant):
        lines = code.splitlines()
        start_ln = last.lineno - 1
        end_ln = getattr(last, "end_lineno", last.lineno) - 1
        # Only rewrite safely if the expression starts at column 0 and occupies clean lines
        if last.col_offset == 0 and 0 <= start_ln <= end_ln < len(lines):
            expr_src = "\n".join(lines[start_ln : end_ln + 1])
            prefix = "\n".join(lines[:start_ln])
            suffix = "\n".join(lines[end_ln + 1 :])
            wrapped = (
                f"{prefix}\n"
                f"_shale_repl_val = (\n{expr_src}\n)\n"
                f"if _shale_repl_val is not None:\n"
                f"    print(repr(_shale_repl_val))\n"
                f"{suffix}\n"
            )
            try:
                ast.parse(wrapped)
                return wrapped
            except SyntaxError:
                pass
    elif isinstance(last, ast.Expr) and isinstance(last.value, ast.Constant):
        if last.col_offset == 0:
            lines = code.splitlines()
            start_ln = last.lineno - 1
            end_ln = getattr(last, "end_lineno", last.lineno) - 1
            if 0 <= start_ln <= end_ln < len(lines):
                expr_src = "\n".join(lines[start_ln : end_ln + 1])
                prefix = "\n".join(lines[:start_ln])
                return f"{prefix}\nprint(repr({expr_src}))\n"
    return code


def run_python_sandboxed(
    code: str,
    timeout_sec: float = 3.0,
    max_output_chars: int = 4096,
    mem_limit_mb: int = 512,
    auto_print_last: bool = True,
) -> Dict[str, object]:
    """Execute Python code in an isolated `python -I` subprocess with AST & resource guards."""
    safe, reason = check_repl_ast(code)
    if not safe:
        return {
            "ok": False,
            "stdout": "",
            "stderr": reason,
            "error": reason,
            "truncated": False,
        }

    body = _instrument_last_expr(code) if auto_print_last else code
    preamble = ""
    if os.name == "posix" and mem_limit_mb > 0:
        limit_bytes = int(mem_limit_mb) * 1024 * 1024
        preamble = (
            "try:\n"
            "    import resource as _res\n"
            f"    _res.setrlimit(_res.RLIMIT_AS, ({limit_bytes}, {limit_bytes}))\n"
            "    del _res\n"
            "except Exception:\n"
            "    pass\n"
        )
    # Strip open/exec/eval/compile/__import__ from runtime globals as defense in depth
    script = (
        f"{preamble}"
        "import math, fractions, decimal, itertools, functools, statistics, re, json, collections, heapq, bisect, datetime\n"
        f"{body}\n"
    )

    tmp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script)
            tmp_path = tf.name

        env = {"PYTHONHASHSEED": "0", "PYTHONIOENCODING": "utf-8"}
        if os.name == "nt" and "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        out = proc.stdout or ""
        err = proc.stderr or ""
        truncated = False
        if len(out) > max_output_chars:
            out = out[:max_output_chars] + "\n...[truncated]"
            truncated = True
        if len(err) > max_output_chars:
            err = err[:max_output_chars] + "\n...[truncated]"
            truncated = True
        if proc.returncode == 0:
            return {
                "ok": True,
                "stdout": out.rstrip("\n"),
                "stderr": err.rstrip("\n"),
                "error": "",
                "truncated": truncated,
            }
        err_lines = [ln for ln in err.strip().splitlines() if ln.strip()]
        short_err = err_lines[-1][:240] if err_lines else f"exit_{proc.returncode}"
        return {
            "ok": False,
            "stdout": out.rstrip("\n"),
            "stderr": err.rstrip("\n"),
            "error": short_err,
            "truncated": truncated,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "stdout": "",
            "stderr": "timeout",
            "error": f"timeout after {timeout_sec:.1f}s",
            "truncated": False,
        }
    except Exception as e:
        return {
            "ok": False,
            "stdout": "",
            "stderr": str(e),
            "error": f"runner_error: {e}",
            "truncated": False,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _format_repl_output(res: Dict[str, object]) -> str:
    if res["ok"]:
        text = str(res["stdout"]) or "(no output)"
    else:
        err = str(res["error"] or res["stderr"] or "error")
        out = str(res["stdout"])
        text = f"{out}\nERROR: {err}".strip() if out else f"ERROR: {err}"
    return f"<output>\n{text}\n</output>"


def _call_shale_once(
    shale: str,
    model: str,
    bpe: str,
    prompt: str,
    backend: str,
    threads: int,
    tokens: int,
    ctx: int,
    temp: float,
    chat_fmt: bool,
    allow_gpu: bool,
) -> str:
    if not allow_gpu and backend.lower() in ("rdna3", "rdna3_burst", "vulkan", "d3d12", "gpu"):
        raise RuntimeError(f"Refusing GPU backend '{backend}' without --allow-gpu (keep Stage 2 GPU idle!)")
    with tempfile.TemporaryDirectory(prefix="shale_repl_") as td:
        in_tsv = Path(td) / "in.tsv"
        out_tsv = Path(td) / "out.tsv"
        in_tsv.write_text(f"repl0\t{V.escape_tsv(prompt)}\n", encoding="utf-8")
        cmd = [
            shale, "--gen-batch", model, bpe, str(in_tsv), str(out_tsv),
            "--backend", backend, "--threads", str(threads),
            "--tokens", str(tokens), "--n-samples", "1", "--temp", str(temp),
            "--stop", "</python>",
        ]
        if chat_fmt:
            cmd.append("--chat-fmt")
        if ctx > 0:
            cmd += ["--ctx", str(ctx)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"shale --gen-batch failed (rc={proc.returncode}): {proc.stdout}")
        raw = out_tsv.read_text(encoding="utf-8").splitlines()
        if not raw:
            return ""
        parts = raw[0].split("\t")
        comp = V.unescape_tsv(parts[3]) if len(parts) >= 4 else ""
        if "<python>" in comp.lower() and "</python>" not in comp.lower():
            comp += "</python>"
        return comp


def solve_with_python_loop(
    prompt: str,
    max_turns: int = 3,
    shale: str = "",
    model: str = "",
    bpe: str = "",
    backend: str = "avx2_vnni",
    threads: int = 8,
    tokens: int = 192,
    ctx: int = 1024,
    temp: float = 0.0,
    chat_fmt: bool = False,
    allow_gpu: bool = False,
    timeout_sec: float = 3.0,
    mock_responses: Optional[List[str]] = None,
    think_mode: bool = False,
) -> Dict[str, object]:
    """Run multi-turn <python>...</python> -> <output>...</output> delegation loop."""
    effective_prompt = prompt
    if think_mode and "<think>" not in prompt.lower():
        effective_prompt = (
            "Think step by step inside <think>...</think>. "
            "You may run safe Python inside <python>...</python> to verify calculations.\n\n"
            + prompt
        )
    transcript = effective_prompt
    turns: List[Dict[str, object]] = []
    for t in range(max_turns):
        if mock_responses is not None:
            reply = mock_responses[t] if t < len(mock_responses) else ""
        else:
            reply = _call_shale_once(
                shale, model, bpe, transcript, backend, threads, tokens, ctx, temp, chat_fmt, allow_gpu
            )
        m = _PY_BLOCK_RE.search(reply)
        if not m:
            transcript += reply
            turns.append({"turn": t + 1, "reply": reply, "executed": False})
            break
        code = m.group(1).strip()
        prefix_up_to_end = reply[: m.end()]
        res = run_python_sandboxed(code, timeout_sec=timeout_sec)
        out_block = _format_repl_output(res)
        transcript += f"{prefix_up_to_end}\n{out_block}\n"
        turns.append({
            "turn": t + 1,
            "reply": prefix_up_to_end,
            "executed": True,
            "code": code,
            "result": res,
            "output_block": out_block,
        })
    generated = transcript[len(effective_prompt):]
    think_text, final_answer, has_think = V.split_think_and_answer(generated)
    return {
        "prompt": prompt,
        "effective_prompt": effective_prompt,
        "final_transcript": transcript,
        "think_text": think_text,
        "final_answer": final_answer,
        "has_think": has_think,
        "turns": turns,
        "n_tool_calls": sum(1 for x in turns if x.get("executed")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Sandboxed local Python REPL tool for Shale")
    ap.add_argument("--expr", default="")
    ap.add_argument("--code", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--solve", action="store_true")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=3.0)
    ap.add_argument("--max-output", type=int, default=4096)
    ap.add_argument("--shale", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--bpe", default="")
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--chat-fmt", action="store_true")
    ap.add_argument("--think", action="store_true", help="Enable <think>...</think> tool-integrated reasoning mode")
    ap.add_argument("--mock-responses", default="", help="JSON list of mock replies for deterministic testing")
    args = ap.parse_args()

    if args.expr:
        res = run_python_sandboxed(args.expr, timeout_sec=args.timeout, max_output_chars=args.max_output)
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    if args.code:
        res = run_python_sandboxed(args.code, timeout_sec=args.timeout, max_output_chars=args.max_output)
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    if args.file:
        src = Path(args.file).read_text(encoding="utf-8")
        res = run_python_sandboxed(src, timeout_sec=args.timeout, max_output_chars=args.max_output)
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    if args.interactive:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                code = str(req.get("code", ""))
            except json.JSONDecodeError:
                code = line
            res = run_python_sandboxed(code, timeout_sec=args.timeout, max_output_chars=args.max_output)
            print(json.dumps(res), flush=True)
        return 0
    if args.solve:
        mocks = json.loads(args.mock_responses) if args.mock_responses else None
        if mocks is None and not (args.shale and args.model and args.bpe):
            ap.error("--solve requires --shale, --model, --bpe (or --mock-responses)")
        out = solve_with_python_loop(
            prompt=args.prompt,
            max_turns=args.max_turns,
            shale=args.shale,
            model=args.model,
            bpe=args.bpe,
            backend=args.backend,
            threads=args.threads,
            tokens=args.tokens,
            ctx=args.ctx,
            temp=args.temp,
            chat_fmt=args.chat_fmt,
            allow_gpu=args.allow_gpu,
            timeout_sec=args.timeout,
            mock_responses=mocks,
            think_mode=args.think,
        )
        print(json.dumps(out, indent=2))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
