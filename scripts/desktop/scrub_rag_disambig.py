#!/usr/bin/env python3
"""Stream-scrub Wikipedia disambiguation stubs from rag_wiki_2026.txt atomically."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Tuple

DISAMBIG_MARKS = (
    "(disambiguation)",
    "may refer to:",
    "usually refer to:",
    "may also refer to:",
    "can refer to:",
    "most commonly refers to:",
)


def is_disambig_passage(passage: str) -> bool:
    head = (passage or "")[:320].lower()
    return any(m in head for m in DISAMBIG_MARKS)


def scrub_file(path: Path, dry_run: bool = False) -> Tuple[int, int, int, int]:
    """Stream \\n\\n-delimited passages, drop disambiguation stubs, replace atomically."""
    if not path.exists():
        raise FileNotFoundError(path)
    bytes_before = path.stat().st_size
    tmp = path.with_name(path.name + ".disambig.tmp")
    kept = 0
    dropped = 0
    bytes_after = 0

    fout = None if dry_run else tmp.open("w", encoding="utf-8", newline="\n")
    try:
        buf: list[str] = []
        with path.open("r", encoding="utf-8", errors="ignore") as fin:
            for line in fin:
                if line.strip() == "":
                    if buf:
                        blk = "".join(buf).strip()
                        buf = []
                        if is_disambig_passage(blk):
                            dropped += 1
                        else:
                            kept += 1
                            chunk = blk + "\n\n"
                            bytes_after += len(chunk.encode("utf-8"))
                            if fout is not None:
                                fout.write(chunk)
                else:
                    buf.append(line)
            if buf:
                blk = "".join(buf).strip()
                if is_disambig_passage(blk):
                    dropped += 1
                else:
                    kept += 1
                    chunk = blk + "\n\n"
                    bytes_after += len(chunk.encode("utf-8"))
                    if fout is not None:
                        fout.write(chunk)
    except Exception:
        if fout is not None:
            fout.close()
        if tmp.exists():
            tmp.unlink()
        raise
    if fout is not None:
        fout.flush()
        os.fsync(fout.fileno())
        fout.close()
        tmp.replace(path)
    return kept, dropped, bytes_before, bytes_after


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Scrub Wikipedia disambiguation stubs from a RAG text pack.")
    ap.add_argument("--path", default="/mnt/f/shale-data/rag_wiki_2026.txt")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    kept, dropped, b0, b1 = scrub_file(Path(args.path), dry_run=args.dry_run)
    mode = "DRY-RUN" if args.dry_run else "DONE"
    print(
        f"[SCRUB-DISAMBIG] {mode} | {args.path} | kept={kept:,} dropped={dropped:,} | "
        f"{b0 / (1024*1024):.2f} MB -> {b1 / (1024*1024):.2f} MB | {time.time() - t0:.2f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
