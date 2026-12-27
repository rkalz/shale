#!/usr/bin/env python3
"""Drop-in local folder indexer for Shale RAG (`rag_local_custom.txt`).

Walks one or more local directories (Markdown notes, dotfiles, project repos,
hardware/car/motherboard manuals) and writes clean `\n\n`-separated passages
prefixed with `[relpath § Heading]` so Shale's BM25 RAG works completely offline.

Usage:
  python3 scripts/desktop/index_local_rag.py \\
    --roots /mnt/f/shale-data/my_notes [/path/to/repo ...] \\
    --out /mnt/f/shale-data/rag_local_custom.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

TEXT_EXTS = {
    ".md", ".txt", ".rst", ".c", ".h", ".cpp", ".hpp", ".py", ".rs", ".zig",
    ".js", ".ts", ".jsx", ".tsx", ".json", ".toml", ".yaml", ".yml", ".ini",
    ".cfg", ".conf", ".sh", ".ps1", ".hlsl", ".glsl", ".comp", ".sql", ".csv",
}
SKIP_DIRS = {
    ".git", ".hg", ".svn", "build", "dist", "target", "node_modules",
    "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", "toolchain",
}
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
WS_NL_RE = re.compile(r"\n{3,}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def extract_pdf_text(path: Path) -> str:
    try:
        import fitz  # type: ignore  # pymupdf
        doc = fitz.open(str(path))
        return "\n\n".join(page.get_text("text") for page in doc)
    except Exception:
        pass
    try:
        from pypdf import PdfReader  # type: ignore
        reader = PdfReader(str(path))
        return "\n\n".join((p.extract_text() or "") for p in reader.pages)
    except Exception:
        print(f"  [SKIP-PDF] {path} (install pypdf or pymupdf to extract PDF manuals)", flush=True)
        return ""


def is_binary_bytes(data: bytes) -> bool:
    if b"\x00" in data[:4096]:
        return True
    return False


def split_into_passages(rel_label: str, text: str, max_chars: int = 1100, min_chars: int = 40) -> List[str]:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    text = WS_NL_RE.sub("\n\n", text)

    sections: List[Tuple[str, str]] = []
    cur_heading = "Overview"
    cur_lines: List[str] = []
    is_md = rel_label.lower().endswith((".md", ".rst"))

    for line in text.split("\n"):
        if is_md:
            m = HEADING_RE.match(line)
            if m:
                body = "\n".join(cur_lines).strip()
                if body:
                    sections.append((cur_heading, body))
                cur_heading = m.group(2).strip()[:80]
                cur_lines = []
                continue
        cur_lines.append(line)
    tail = "\n".join(cur_lines).strip()
    if tail:
        sections.append((cur_heading, tail))

    passages: List[str] = []
    for heading, body in sections:
        paras = [p.strip() for p in body.split("\n\n") if p.strip()]
        buf = ""
        for p in paras:
            if len(p) > max_chars:
                if len(buf) >= min_chars:
                    passages.append(f"[{rel_label} § {heading}] {buf}")
                    buf = ""
                for i in range(0, len(p), max_chars):
                    chunk = p[i : i + max_chars].strip()
                    if len(chunk) >= min_chars:
                        passages.append(f"[{rel_label} § {heading}] {chunk}")
                continue
            cand = f"{buf}\n{p}".strip() if buf else p
            if len(cand) <= max_chars:
                buf = cand
            else:
                if len(buf) >= min_chars:
                    passages.append(f"[{rel_label} § {heading}] {buf}")
                buf = p
        if len(buf) >= min_chars:
            passages.append(f"[{rel_label} § {heading}] {buf}")
    return passages


def iter_files(root: Path, max_file_mb: float) -> Iterable[Path]:
    max_bytes = int(max_file_mb * 1024 * 1024)
    if root.is_file():
        yield root
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS and not d.startswith(".cache")]
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            ext = p.suffix.lower()
            if ext not in TEXT_EXTS and ext != ".pdf":
                continue
            try:
                if p.stat().st_size > max_bytes or p.stat().st_size == 0:
                    continue
            except OSError:
                continue
            yield p


def ensure_default_readme(notes_dir: Path) -> None:
    notes_dir.mkdir(parents=True, exist_ok=True)
    readme = notes_dir / "README.md"
    if readme.exists():
        return
    readme.write_text(
        "# Shale Local RAG Notes & Manuals\n\n"
        "Drop your personal Markdown notes, dotfiles, hardware/motherboard/car manuals,\n"
        "appliance guides, or code project docs in this folder (all completely offline).\n\n"
        "## Refreshing `rag_local_custom.txt`\n\n"
        "Run from the Shale repo root (WSL2 or Windows Python):\n\n"
        "```bash\n"
        "python3 scripts/desktop/index_local_rag.py \\\n"
        "  --roots /mnt/f/shale-data/my_notes \\\n"
        "  --out /mnt/f/shale-data/rag_local_custom.txt\n"
        "```\n\n"
        "Pass extra folders (such as an active repo) to `--roots` to include them too:\n\n"
        "```bash\n"
        "python3 scripts/desktop/index_local_rag.py \\\n"
        "  --roots /mnt/f/shale-data/my_notes /path/to/your/project/docs \\\n"
        "  --out /mnt/f/shale-data/rag_local_custom.txt\n"
        "```\n\n"
        "## Supported Formats\n\n"
        "- Markdown (`.md`), plain text (`.txt`), reStructuredText (`.rst`)\n"
        "- Source & config files (`.c`, `.h`, `.cpp`, `.py`, `.rs`, `.zig`, `.js`, `.ts`, `.toml`, `.yaml`, `.json`, `.ini`, `.ps1`, `.sh`, `.hlsl`, `.comp`)\n"
        "- PDF manuals (`.pdf`) when `pypdf` or `pymupdf` (`fitz`) is installed\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", default=["/mnt/f/shale-data/my_notes"])
    ap.add_argument("--out", default="/mnt/f/shale-data/rag_local_custom.txt")
    ap.add_argument("--max-chars", type=int, default=1100)
    ap.add_argument("--max-file-mb", type=float, default=2.0)
    ap.add_argument("--max-total-mb", type=float, default=16.0)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    max_total_bytes = int(args.max_total_mb * 1024 * 1024)

    all_passages: List[str] = []
    files_indexed = 0
    total_bytes = 0

    for root_s in args.roots:
        root = Path(root_s)
        if root_s.rstrip("/\\").endswith("my_notes"):
            ensure_default_readme(root)
        if not root.exists():
            print(f"  [WARN] Root does not exist, skipping: {root}", flush=True)
            continue
        for fp in iter_files(root, args.max_file_mb):
            if total_bytes >= max_total_bytes:
                break
            rel = str(fp.relative_to(root)).replace("\\", "/") if root.is_dir() else fp.name
            if root.is_dir() and len(args.roots) > 1:
                rel = f"{root.name}/{rel}"
            if fp.suffix.lower() == ".pdf":
                text = extract_pdf_text(fp)
            else:
                raw = fp.read_bytes()
                if is_binary_bytes(raw):
                    continue
                text = raw.decode("utf-8", errors="ignore")
            ps = split_into_passages(rel, text, max_chars=args.max_chars)
            if ps:
                files_indexed += 1
                for p in ps:
                    clean_p = p.replace("\n\n", "\n").strip()
                    b_len = len(clean_p.encode("utf-8", errors="ignore")) + 2
                    if total_bytes + b_len > max_total_bytes:
                        break
                    all_passages.append(clean_p)
                    total_bytes += b_len

    out_path.write_text("\n\n".join(all_passages) + ("\n\n" if all_passages else ""), encoding="utf-8")
    meta = {
        "file": out_path.name,
        "roots": args.roots,
        "files_indexed": files_indexed,
        "passages": len(all_passages),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
    }
    print(f"[LOCAL-RAG] Indexed {files_indexed} file(s) -> {len(all_passages)} passages ({meta['bytes']/1024:.1f} KB) -> {out_path}")
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
