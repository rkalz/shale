"""Symbol-boundary context packer for the Shale coding harness.

Uses Python's `ast` module for `.py` files and a brace-balanced C/C++/TS/JS scanner
for systems/web code. Prefers `rg` for fast repo search with a pure-Python fallback.
"""

from __future__ import annotations

import ast
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import sys
_HARNESS_DIR = str(Path(__file__).resolve().parent)
if _HARNESS_DIR not in sys.path:
    sys.path.insert(0, _HARNESS_DIR)
from _symbol_index import (  # noqa: E402, F401
    C_CTRL_WORDS,
    C_FUNC_RE,
    C_TYPE_RE,
    CODE_EXTS,
    SKIP_DIRS,
    TS_FUNC_RE,
    Symbol,
    _find_matching_brace,
    _index_brace_symbols,
    _index_python_symbols,
    index_file_symbols,
    search_repo,
)
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
    "fix", "bug", "error", "test", "tests", "fail", "failing", "failed", "make",
    "should", "return", "value", "function", "method", "class", "file", "line",
    "code", "add", "update", "change", "check", "use", "using", "not", "all",
}
def _extract_keywords(task: str, error_text: str) -> List[str]:
    seen: Set[str] = set()
    kws: List[str] = []
    for src in (error_text, task):
        for w in WORD_RE.findall(src):
            wl = w.lower()
            if wl in STOP_WORDS or wl in seen:
                continue
            seen.add(wl)
            kws.append(w)
    return kws[:12]


def _render_lines(lines: Sequence[str], start_line: int, end_line: int) -> str:
    s = max(1, start_line)
    e = min(len(lines), end_line)
    return "\n".join(f"{i:4d}: {lines[i - 1]}" for i in range(s, e + 1))


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def _tokenize_code(text: str) -> List[str]:
    toks: List[str] = []
    for raw in _IDENT_RE.findall(text):
        low = raw.lower()
        toks.append(low)
        if "_" in raw:
            for part in low.split("_"):
                if len(part) >= 2:
                    toks.append(part)
        split_c = _CAMEL_RE.sub(r"\1 \2", raw).lower()
        if " " in split_c:
            for part in split_c.split():
                if len(part) >= 2:
                    toks.append(part)
    return toks


@dataclass
class RepoChunk:
    path: str
    symbol: str
    kind: str
    start_line: int
    end_line: int
    text: str
    tf: Counter
    length: int


class RepoRagIndex:
    """Incremental symbol-boundary Okapi BM25 index with live .silrag export."""

    def __init__(self, repo_root: Path, max_file_bytes: int = 512_000) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.max_file_bytes = max_file_bytes
        self._cache: Dict[str, Tuple[int, int, List[RepoChunk]]] = {}
        self._chunks: List[RepoChunk] = []
        self._df: Counter = Counter()
        self._avgdl: float = 1.0

    def _chunk_file(self, rel: str, fp: Path) -> List[RepoChunk]:
        text = fp.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()
        if not lines:
            return []
        syms = index_file_symbols(self.repo_root, rel)
        chunks: List[RepoChunk] = []
        if syms:
            for s in syms:
                body = _render_lines(lines, s.start_line, min(s.end_line, s.start_line + 120))
                hdr = f"[{rel} | {s.kind} {s.name} L{s.start_line}-L{s.end_line}]"
                full = f"{hdr}\n{body}"
                toks = _tokenize_code(full)
                chunks.append(RepoChunk(rel, s.name, s.kind, s.start_line, s.end_line, full, Counter(toks), max(1, len(toks))))
        else:
            win = 80
            stride = 60
            for start in range(1, len(lines) + 1, stride):
                end = min(len(lines), start + win - 1)
                body = _render_lines(lines, start, end)
                hdr = f"[{rel} | lines L{start}-L{end}]"
                full = f"{hdr}\n{body}"
                toks = _tokenize_code(full)
                chunks.append(RepoChunk(rel, f"L{start}-L{end}", "chunk", start, end, full, Counter(toks), max(1, len(toks))))
                if end >= len(lines):
                    break
        return chunks

    def refresh(self) -> Tuple[int, int, int]:
        """Incrementally re-index added/modified files and drop deleted ones."""
        seen: Set[str] = set()
        updated = 0
        for dirpath, dirnames, filenames in os.walk(self.repo_root):
            dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
            for fn in sorted(filenames):
                fp = Path(dirpath) / fn
                if fp.suffix.lower() not in CODE_EXTS:
                    continue
                try:
                    st = fp.stat()
                except OSError:
                    continue
                if st.st_size > self.max_file_bytes:
                    continue
                rel = str(fp.resolve().relative_to(self.repo_root)).replace("\\", "/")
                seen.add(rel)
                prev = self._cache.get(rel)
                if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
                    continue
                self._cache[rel] = (st.st_mtime_ns, st.st_size, self._chunk_file(rel, fp))
                updated += 1

        removed_keys = [k for k in self._cache.keys() if k not in seen]
        for k in removed_keys:
            del self._cache[k]

        if updated > 0 or removed_keys or not self._chunks:
            all_chunks: List[RepoChunk] = []
            df: Counter = Counter()
            tot_len = 0
            for _m, _sz, cl in self._cache.values():
                for ch in cl:
                    all_chunks.append(ch)
                    tot_len += ch.length
                    for term in ch.tf.keys():
                        df[term] += 1
            self._chunks = all_chunks
            self._df = df
            self._avgdl = (tot_len / len(all_chunks)) if all_chunks else 1.0
        return updated, len(removed_keys), len(self._chunks)

    def query(self, text: str, top_k: int = 6) -> List[RepoChunk]:
        if not self._chunks:
            self.refresh()
        if not self._chunks:
            return []
        q_toks = _tokenize_code(text)
        if not q_toks:
            return []
        n_docs = len(self._chunks)
        k1 = 1.2
        b = 0.75
        scores: List[Tuple[float, RepoChunk]] = []
        uniq_q = set(q_toks)
        for ch in self._chunks:
            sc = 0.0
            dl_norm = k1 * (1.0 - b + b * (ch.length / self._avgdl))
            for qt in uniq_q:
                tf = ch.tf.get(qt, 0)
                if tf <= 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                sc += idf * (tf * (k1 + 1.0)) / (tf + dl_norm)
            if sc > 0.0:
                scores.append((sc, ch))
        scores.sort(key=lambda x: (-x[0], x[1].path, x[1].start_line))
        return [c for _s, c in scores[:top_k]]

    def export_silrag(self, out_path: Path, shale_bin: Path) -> Path:
        if not self._chunks:
            self.refresh()
        out_path = Path(out_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
            tmp_txt = Path(tf.name)
            blocks = [ch.text.replace("\n\n", "\n").strip() for ch in self._chunks if ch.text.strip()]
            tf.write("\n\n".join(blocks) + "\n\n")
        try:
            proc = subprocess.run(
                [str(shale_bin), "--build-rag-index", str(tmp_txt), str(out_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"--build-rag-index failed (rc={proc.returncode}): {proc.stdout}")
        finally:
            tmp_txt.unlink(missing_ok=True)
        return out_path


def pack_context(
    repo_root: Path,
    task: str,
    target_files: Optional[Sequence[str]] = None,
    error_text: str = "",
    char_budget: int = 10000,
    use_bm25: bool = True,
    repo_index: Optional[RepoRagIndex] = None,
) -> str:
    repo_root = Path(repo_root).resolve()
    keywords = _extract_keywords(task, error_text)
    kw_low = {k.lower() for k in keywords}

    chosen_files: List[str] = []
    seen_files: Set[str] = set()
    if target_files:
        for tf in target_files:
            rel = str(tf).replace("\\", "/").lstrip("./")
            if (repo_root / rel).is_file() and rel not in seen_files:
                chosen_files.append(rel)
                seen_files.add(rel)

    bm25_hits: List[RepoChunk] = []
    if use_bm25 and not target_files:
        idx = repo_index if repo_index is not None else RepoRagIndex(repo_root)
        bm25_hits = idx.query(f"{task}\n{error_text}", top_k=6)
        for ch in bm25_hits:
            if ch.path not in seen_files:
                chosen_files.append(ch.path)
                seen_files.add(ch.path)

    if len(chosen_files) < 5:
        for kw in keywords[:6]:
            for rel, _ln, _txt in search_repo(repo_root, kw, max_hits=6):
                if rel not in seen_files:
                    chosen_files.append(rel)
                    seen_files.add(rel)
                    if len(chosen_files) >= 6:
                        break
            if len(chosen_files) >= 6:
                break

    sections: List[str] = []
    used = 0

    def _add(block: str) -> bool:
        nonlocal used
        if not block:
            return True
        if used + len(block) + 2 > char_budget:
            rem = char_budget - used - 2
            if rem > 120:
                sections.append(block[:rem] + "\n... [truncated]")
                used = char_budget
            return False
        sections.append(block)
        used += len(block) + 2
        return True

    if error_text.strip():
        _add(f"## Latest Test / Build Error\n{error_text.strip()[: min(1800, char_budget // 4)]}")

    if bm25_hits:
        for ch in bm25_hits:
            if not _add(f"## {ch.text}"):
                break
        result = "\n\n".join(sections)
        return result[:char_budget] if len(result) > char_budget else result

    # Rank symbols inside chosen files: matching keywords first, then compact outlines
    ref_sigs: List[str] = []
    ranked_bodies: List[Tuple[int, str, Symbol, str]] = []
    for f_idx, rel in enumerate(chosen_files):
        fp = repo_root / rel
        lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        syms = index_file_symbols(repo_root, rel)
        if not syms:
            body = _render_lines(lines, 1, min(len(lines), 120))
            dummy = Symbol(rel, rel, "file", 1, min(len(lines), 120), rel)
            ranked_bodies.append((5 - f_idx, rel, dummy, body))
            continue
        for sym in syms:
            score = 0
            if target_files and rel in [str(t).replace("\\", "/").lstrip("./") for t in target_files]:
                score += 4
            if sym.name.lower() in kw_low:
                score += 10
            for kw in kw_low:
                if kw in sym.name.lower() or kw in sym.signature.lower():
                    score += 3
            body = _render_lines(lines, sym.start_line, sym.end_line)
            if score >= 4 or (f_idx == 0 and len(syms) <= 6):
                ranked_bodies.append((score, rel, sym, body))
            else:
                ref_sigs.append(f"{rel}:{sym.start_line}: {sym.signature}")

    ranked_bodies.sort(key=lambda x: (-x[0], x[1], x[2].start_line))
    for _score, rel, sym, body in ranked_bodies:
        hdr = f"## File: {rel} ({sym.kind} {sym.name}, L{sym.start_line}-L{sym.end_line})\n"
        if not _add(hdr + body):
            break

    if ref_sigs and used < char_budget - 160:
        _add("## Referenced Symbols\n" + "\n".join(ref_sigs[:40]))

    result = "\n\n".join(sections)
    if len(result) > char_budget:
        result = result[:char_budget]
    return result
