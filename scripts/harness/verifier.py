"""Parallel isolated git-worktree candidate verifier and error compressor."""

from __future__ import annotations

import concurrent.futures
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from .patcher import PatchBlock, PatchResult, apply_patch_blocks, parse_patch_blocks

_WORKTREE_LOCK = threading.Lock()
_ERR_PATTERNS = re.compile(
    r"(?:"
    r"error:|fatal error:|undefined reference|AssertionError|TypeError|ValueError|"
    r"SyntaxError|NameError|AttributeError|IndexError|KeyError|ZeroDivisionError|"
    r"FAILED |FAIL |ERROR |Traceback \(most recent call last\)|"
    r":\d+:\d*:\s*(?:error|warning):|^\s*File \".+\", line \d+|^\s*E\s+"
    r")",
    re.IGNORECASE,
)


@dataclass
class CandidateResult:
    index: int
    raw_output: str
    passed: bool
    stage: str  # "pass", "parse", "apply", "cap", "timeout", "test"
    exit_code: Optional[int] = None
    elapsed_sec: float = 0.0
    applied_files: List[str] = field(default_factory=list)
    diff_lines: int = 0
    match_tiers: List[str] = field(default_factory=list)
    error_summary: str = ""
    blocks: List[PatchBlock] = field(default_factory=list)


def compress_error_output(stdout: str, stderr: str, max_chars: int = 1500) -> str:
    combined = "\n".join(part.strip() for part in (stderr, stdout) if part and part.strip())
    if not combined:
        return "(no output)"
    lines = combined.splitlines()
    picked: List[str] = []
    seen = set()
    for i, ln in enumerate(lines):
        if _ERR_PATTERNS.search(ln):
            # Include concise surrounding context for tracebacks/errors
            start = max(0, i - 1) if "E " in ln or "error:" in ln.lower() else i
            end = min(len(lines), i + 2)
            for j in range(start, end):
                txt = lines[j].rstrip()
                if txt and j not in seen:
                    seen.add(j)
                    picked.append(txt)
    if not picked:
        # Keep head + tail if no specific pattern matched
        if len(lines) <= 24:
            picked = lines
        else:
            picked = lines[:8] + ["..."] + lines[-14:]
    out = "\n".join(picked)
    if len(out) > max_chars:
        half = (max_chars - 24) // 2
        out = out[:half] + "\n... [truncated] ...\n" + out[-half:]
    return out


def _git(repo_root: Path, args: Sequence[str], timeout: float = 30.0) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )


def _eval_one_candidate(
    repo_root: Path,
    idx: int,
    raw_output: str,
    test_cmd: str,
    default_file: Optional[str],
    timeout_sec: float,
    max_files: int,
    max_diff_lines: int,
    base_ref: str,
) -> CandidateResult:
    t0 = time.time()
    blocks = parse_patch_blocks(raw_output, default_file=default_file)
    if not blocks:
        return CandidateResult(
            index=idx,
            raw_output=raw_output,
            passed=False,
            stage="parse",
            elapsed_sec=round(time.time() - t0, 3),
            error_summary="No valid SEARCH/REPLACE blocks parsed from model reply.",
        )

    wt_parent = Path(tempfile.mkdtemp(prefix=f"shale_wt_{idx}_"))
    wt_dir = wt_parent / "repo"
    wt_added = False
    try:
        with _WORKTREE_LOCK:
            add = _git(repo_root, ["worktree", "add", "--detach", str(wt_dir), base_ref])
        if add.returncode != 0:
            return CandidateResult(
                index=idx,
                raw_output=raw_output,
                passed=False,
                stage="apply",
                elapsed_sec=round(time.time() - t0, 3),
                error_summary=f"git worktree add failed: {compress_error_output(add.stdout, add.stderr, 400)}",
                blocks=blocks,
            )
        wt_added = True

        pr: PatchResult = apply_patch_blocks(wt_dir, blocks)
        if not pr.ok:
            return CandidateResult(
                index=idx,
                raw_output=raw_output,
                passed=False,
                stage="apply",
                elapsed_sec=round(time.time() - t0, 3),
                error_summary="\n".join(pr.diagnostics)[:1500],
                blocks=blocks,
            )
        if len(pr.applied_files) > max_files or pr.diff_lines > max_diff_lines:
            return CandidateResult(
                index=idx,
                raw_output=raw_output,
                passed=False,
                stage="cap",
                elapsed_sec=round(time.time() - t0, 3),
                applied_files=pr.applied_files,
                diff_lines=pr.diff_lines,
                match_tiers=pr.match_tiers,
                error_summary=(
                    f"Patch exceeded cap: files={len(pr.applied_files)}/{max_files}, "
                    f"diff_lines={pr.diff_lines}/{max_diff_lines}."
                ),
                blocks=blocks,
            )

        try:
            proc = subprocess.run(
                test_cmd,
                cwd=str(wt_dir),
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            out_s = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="ignore") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            return CandidateResult(
                index=idx,
                raw_output=raw_output,
                passed=False,
                stage="timeout",
                elapsed_sec=round(time.time() - t0, 3),
                applied_files=pr.applied_files,
                diff_lines=pr.diff_lines,
                match_tiers=pr.match_tiers,
                error_summary=f"Test timed out after {timeout_sec:.0f}s.\n{compress_error_output(out_s, err_s, 1000)}",
                blocks=blocks,
            )

        if proc.returncode == 0:
            return CandidateResult(
                index=idx,
                raw_output=raw_output,
                passed=True,
                stage="pass",
                exit_code=0,
                elapsed_sec=round(time.time() - t0, 3),
                applied_files=pr.applied_files,
                diff_lines=pr.diff_lines,
                match_tiers=pr.match_tiers,
                blocks=blocks,
            )
        return CandidateResult(
            index=idx,
            raw_output=raw_output,
            passed=False,
            stage="test",
            exit_code=proc.returncode,
            elapsed_sec=round(time.time() - t0, 3),
            applied_files=pr.applied_files,
            diff_lines=pr.diff_lines,
            match_tiers=pr.match_tiers,
            error_summary=compress_error_output(proc.stdout, proc.stderr, 1500),
            blocks=blocks,
        )
    finally:
        if wt_added:
            with _WORKTREE_LOCK:
                _git(repo_root, ["worktree", "remove", "--force", str(wt_dir)])
        shutil.rmtree(wt_parent, ignore_errors=True)
        with _WORKTREE_LOCK:
            _git(repo_root, ["worktree", "prune"])


def verify_candidates_parallel(
    repo_root: Path,
    candidates: Sequence[str],
    test_cmd: str,
    *,
    default_file: Optional[str] = None,
    timeout_sec: float = 60.0,
    max_files: int = 8,
    max_diff_lines: int = 400,
    max_workers: int = 8,
    base_ref: str = "HEAD",
) -> List[CandidateResult]:
    repo_root = Path(repo_root).resolve()
    if not candidates:
        return []
    workers = max(1, min(max_workers, len(candidates)))
    results: List[CandidateResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                _eval_one_candidate,
                repo_root,
                idx,
                cand,
                test_cmd,
                default_file,
                timeout_sec,
                max_files,
                max_diff_lines,
                base_ref,
            )
            for idx, cand in enumerate(candidates)
        ]
        for fut in futs:
            results.append(fut.result())

    stage_rank = {"pass": 0, "test": 1, "timeout": 2, "cap": 3, "apply": 4, "parse": 5}
    results.sort(key=lambda r: (stage_rank.get(r.stage, 9), r.diff_lines, r.index))
    return results
