"""AST/brace-balanced symbol indexer and repo search helpers for context_packer."""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

SKIP_DIRS = {
    ".git", "build", "node_modules", "toolchain", "__pycache__",
    ".pytest_cache", ".mypy_cache", "dist", ".venv", "venv",
}
CODE_EXTS = {
    ".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx",
    ".ts", ".tsx", ".js", ".jsx", ".rs", ".go",
}
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
C_CTRL_WORDS = {"if", "for", "while", "switch", "catch", "else", "do", "sizeof", "return"}
C_FUNC_RE = re.compile(
    r"^\s*(?:[A-Za-z_][A-Za-z0-9_*\s]*?\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(([^;{}]*)\)\s*(?:const\s*)?(?:\{|$)"
)
C_TYPE_RE = re.compile(
    r"^\s*(?:typedef\s+)?(?:struct|enum|union|class)\s+([A-Za-z_][A-Za-z0-9_]*)?"
)
TS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface|type)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


@dataclass
class Symbol:
    path: str
    name: str
    kind: str
    start_line: int
    end_line: int
    signature: str


def _index_python_symbols(rel_path: str, text: str) -> List[Symbol]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines()
    out: List[Symbol] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = int(getattr(node, "lineno", 1))
            end = int(getattr(node, "end_lineno", start))
            sig = lines[start - 1].strip() if 1 <= start <= len(lines) else node.name
            if isinstance(node, ast.ClassDef):
                kind = "class"
            elif isinstance(node, ast.AsyncFunctionDef):
                kind = "async_def"
            else:
                kind = "def"
            out.append(Symbol(rel_path, node.name, kind, start, end, sig))
    out.sort(key=lambda s: (s.start_line, -s.end_line))
    return out


def _find_matching_brace(lines: Sequence[str], start_idx: int) -> int:
    depth = 0
    seen_open = False
    in_str: Optional[str] = None
    for idx in range(start_idx, len(lines)):
        line = lines[idx]
        # Strip // line comments naively outside strings
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch == "/" and i + 1 < n and line[i + 1] == "/":
                break
            if ch in ('"', "'", "`"):
                in_str = ch
                i += 1
                continue
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
                if seen_open and depth <= 0:
                    return idx + 1
            i += 1
    return min(len(lines), start_idx + 1)


def _index_brace_symbols(rel_path: str, text: str, is_ts: bool = False) -> List[Symbol]:
    lines = text.splitlines()
    out: List[Symbol] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            i += 1
            continue
        if is_ts:
            m_ts = TS_FUNC_RE.match(raw)
            if m_ts:
                name = m_ts.group(1)
                end = _find_matching_brace(lines, i) if "{" in raw else (i + 1)
                kind = "type" if "type " in stripped else ("class" if "class " in stripped else "function")
                out.append(Symbol(rel_path, name, kind, i + 1, end, stripped[:160]))
                i = max(i + 1, end if end > i + 1 else i + 1)
                continue
        m_ty = C_TYPE_RE.match(raw)
        if m_ty and ("{" in raw or (i + 1 < len(lines) and lines[i + 1].lstrip().startswith("{"))):
            end = _find_matching_brace(lines, i)
            name = m_ty.group(1) or ""
            if not name and end <= len(lines):
                m_td = re.search(r"\}\s*([A-Za-z_][A-Za-z0-9_]*)\s*;", lines[end - 1])
                if m_td:
                    name = m_td.group(1)
            if name:
                out.append(Symbol(rel_path, name, "type", i + 1, end, stripped[:160]))
                i = max(i + 1, end)
                continue
        m_fn = C_FUNC_RE.match(raw)
        if m_fn and not raw.startswith((" ", "\t")) and not stripped.endswith(";"):
            name = m_fn.group(1)
            if name not in C_CTRL_WORDS:
                has_brace = "{" in raw or (i + 1 < len(lines) and lines[i + 1].lstrip().startswith("{"))
                if has_brace:
                    end = _find_matching_brace(lines, i)
                    out.append(Symbol(rel_path, name, "function", i + 1, end, stripped[:160]))
                    i = max(i + 1, end)
                    continue
        i += 1
    return out


def index_file_symbols(repo_root: Path, rel_path: str) -> List[Symbol]:
    fp = repo_root / rel_path
    if not fp.is_file():
        return []
    text = fp.read_text(encoding="utf-8", errors="ignore")
    ext = fp.suffix.lower()
    if ext == ".py":
        return _index_python_symbols(rel_path, text)
    if ext in (".ts", ".tsx", ".js", ".jsx"):
        return _index_brace_symbols(rel_path, text, is_ts=True)
    if ext in (".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".rs", ".go"):
        return _index_brace_symbols(rel_path, text, is_ts=False)
    return []


def search_repo(repo_root: Path, query: str, max_hits: int = 20) -> List[Tuple[str, int, str]]:
    if not query.strip():
        return []
    rg = shutil.which("rg")
    if rg:
        cmd = [
            rg, "--line-number", "--no-heading", "--fixed-strings",
            "--max-count", "4", "--glob", "!.git", "--glob", "!build",
            "--glob", "!node_modules", "--glob", "!toolchain", "--glob", "!__pycache__",
            query, str(repo_root),
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10, check=False)
            hits: List[Tuple[str, int, str]] = []
            for line in proc.stdout.splitlines():
                parts = line.split(":", 2)
                if len(parts) < 3:
                    continue
                try:
                    rel = str(Path(parts[0]).resolve().relative_to(repo_root.resolve())).replace("\\", "/")
                    ln = int(parts[1])
                except Exception:
                    continue
                hits.append((rel, ln, parts[2].strip()[:160]))
                if len(hits) >= max_hits:
                    break
            return hits
        except Exception:
            pass

    hits = []
    q_low = query.lower()
    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            if fp.suffix.lower() not in CODE_EXTS:
                continue
            try:
                if fp.stat().st_size > 512_000:
                    continue
                rel = str(fp.resolve().relative_to(repo_root.resolve())).replace("\\", "/")
                for ln_no, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if q_low in line.lower():
                        hits.append((rel, ln_no, line.strip()[:160]))
                        if len(hits) >= max_hits:
                            return hits
            except OSError:
                continue
    return hits


