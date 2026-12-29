"""Shared multiple-choice evaluation runner helpers for Shale eval CLIs."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_RLVR_DIR = str(Path(__file__).resolve().parents[2] / "rlvr")
if _RLVR_DIR not in sys.path:
    sys.path.insert(0, _RLVR_DIR)

import verifiers as V  # noqa: E402


def _to_bin_path(path: Path, is_win_exe: bool) -> str:
    s = str(path.resolve())
    if is_win_exe and s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
        return f"{s[5].upper()}:\\" + s[7:].replace("/", "\\")
    return s


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _clean_tsv_field(s: str) -> str:
    return (
        s.replace("\x85", "...")
        .replace("\u2028", " ")
        .replace("\u2029", " ")
        .replace("\x0b", " ")
        .replace("\x0c", " ")
    )


def _fmt_field(s: str, clean_tsv: bool) -> str:
    return _clean_tsv_field(s) if clean_tsv else s


def _score_mc_cmd(
    shale: str,
    model: str,
    bpe: str,
    in_tsv: Path,
    out_tsv: Path,
    backend: str,
    threads: int,
    ctx: int,
    kv: str = "",
    max_items: int = 0,
) -> Tuple[List[str], str | None]:
    is_win_exe = shale.lower().endswith(".exe")
    repo_root = Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale")
    repo_cwd = str(repo_root) if is_win_exe and repo_root.exists() else None
    cmd = [
        shale, "--score-mc",
        _to_bin_path(Path(model), is_win_exe),
        _to_bin_path(Path(bpe), is_win_exe),
        _to_bin_path(in_tsv, is_win_exe),
        _to_bin_path(out_tsv, is_win_exe),
        "--backend", backend, "--threads", str(threads),
    ]
    if kv:
        cmd += ["--kv", kv]
    if max_items > 0:
        cmd += ["--max-items", str(max_items)]
    if ctx > 0:
        cmd += ["--ctx", str(ctx)]
    return cmd, repo_cwd


def run_mc_task(
    shale: str,
    model: str,
    bpe: str,
    task: str,
    data_path: Path,
    backend: str,
    threads: int,
    ctx: int,
    tmp_dir: Path,
    dry_run: bool = False,
    clean_tsv: bool = False,
    log_style: str = "generalist",
    kv: str = "",
    max_items: int = 0,
) -> Dict[str, Any]:
    rows = load_jsonl(data_path)
    if max_items > 0:
        rows = rows[:max_items]
    in_tsv = tmp_dir / f"{task}_in.tsv"
    out_tsv = tmp_dir / f"{task}_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            parts = [str(r["id"]), str(r["gold_idx"]), V.escape_tsv(_fmt_field(r["prompt"], clean_tsv))]
            for c in r["choices"]:
                parts.append(V.escape_tsv(_fmt_field(c, clean_tsv)))
            f.write("\t".join(parts) + "\n")

    if dry_run:
        parsed = [ln.split("\t") for ln in in_tsv.read_text(encoding="utf-8").split("\n") if ln.strip()]
        assert len(parsed) == len(rows), f"{task}: TSV row mismatch {len(parsed)} vs {len(rows)}"
        for parts, r in zip(parsed, rows):
            assert int(parts[1]) == int(r["gold_idx"])
            assert V.unescape_tsv(parts[2]) == _fmt_field(r["prompt"], clean_tsv)
            assert len(parts) == 3 + len(r["choices"])
        print(f"  [{task}] DRY-RUN PASS | N={len(rows)} TSV round-trip OK")
        return {
            "task": task, "type": "mc", "dry_run": True, "n": len(rows),
            "acc_norm": 0.0, "acc_raw": 0.0, "ok_raw": 0, "ok_norm": 0, "elapsed_sec": 0.0,
        }

    cmd, repo_cwd = _score_mc_cmd(shale, model, bpe, in_tsv, out_tsv, backend, threads, ctx, kv=kv, max_items=max_items)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=repo_cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"--score-mc failed for {task} (rc={proc.returncode}):\n{proc.stdout}")

    preds = []
    ok_raw = 0
    ok_norm = 0
    lines = out_tsv.read_text(encoding="utf-8").splitlines() if log_style == "tier2" else out_tsv.open("r", encoding="utf-8")
    try:
        for line in lines:
            parts = line.rstrip("\n").split("\t") if log_style != "tier2" else line.split("\t")
            if len(parts) < 6:
                continue
            item_id, gold_s, pr_s, pn_s, raw_csv, norm_csv = parts[:6]
            gold, pr, pn = int(gold_s), int(pr_s), int(pn_s)
            if pr == gold:
                ok_raw += 1
            if pn == gold:
                ok_norm += 1
            preds.append({
                "id": item_id, "gold": gold, "pred_raw": pr, "pred_norm": pn,
                "raw": [float(x) for x in raw_csv.split(",")],
                "norm": [float(x) for x in norm_csv.split(",")],
            })
    finally:
        if hasattr(lines, "close"):
            lines.close()

    n = len(preds)
    if log_style == "tier2":
        print(f"  [{task}] N={n} norm={100.0 * ok_norm / n if n else 0:.2f}% raw={100.0 * ok_raw / n if n else 0:.2f}% ({dt:.1f}s)")
    else:
        summary_line = [ln for ln in proc.stdout.splitlines() if "[SCORE-MC]" in ln]
        print(f"  [{task}] " + (summary_line[-1] if summary_line else f"N={n} raw={ok_raw}/{n} norm={ok_norm}/{n}"))
    return {
        "task": task, "type": "mc", "n": n,
        "acc_raw": (ok_raw / n) if n else 0.0, "acc_norm": (ok_norm / n) if n else 0.0,
        "ok_raw": ok_raw, "ok_norm": ok_norm, "elapsed_sec": round(dt, 2), "preds": preds,
    }


def run_mc_tasks_batched(
    shale: str,
    model: str,
    bpe: str,
    task_specs: List[Tuple[str, Path]],
    backend: str,
    threads: int,
    ctx: int,
    tmp_dir: Path,
    dry_run: bool = False,
    clean_tsv: bool = False,
    log_style: str = "generalist",
    kv: str = "",
    max_items: int = 0,
) -> Dict[str, Dict[str, Any]]:
    """Score multiple MC tasks in a single `shale --score-mc` model load."""
    if not task_specs:
        return {}
    if dry_run or len(task_specs) == 1:
        return {
            task: run_mc_task(
                shale, model, bpe, task, data_path, backend, threads, ctx, tmp_dir,
                dry_run=dry_run, clean_tsv=clean_tsv, log_style=log_style, kv=kv, max_items=max_items,
            )
            for task, data_path in task_specs
        }

    in_tsv = tmp_dir / "all_mc_in.tsv"
    out_tsv = tmp_dir / "all_mc_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for task, data_path in task_specs:
            rows = load_jsonl(data_path)
            if max_items > 0:
                rows = rows[:max_items]
            for r in rows:
                parts = [f"{task}::{r['id']}", str(r["gold_idx"]), V.escape_tsv(_fmt_field(r["prompt"], clean_tsv))]
                for c in r["choices"]:
                    parts.append(V.escape_tsv(_fmt_field(c, clean_tsv)))
                f.write("\t".join(parts) + "\n")

    cmd, repo_cwd = _score_mc_cmd(shale, model, bpe, in_tsv, out_tsv, backend, threads, ctx, kv=kv)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=repo_cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Batched --score-mc failed (rc={proc.returncode}):\n{proc.stdout}")

    grouped: Dict[str, List[Dict[str, Any]]] = {task: [] for task, _ in task_specs}
    ok_raw_map: Dict[str, int] = {task: 0 for task, _ in task_specs}
    ok_norm_map: Dict[str, int] = {task: 0 for task, _ in task_specs}
    lines = out_tsv.read_text(encoding="utf-8").splitlines() if log_style == "tier2" else out_tsv.open("r", encoding="utf-8")
    try:
        for line in lines:
            parts = line.rstrip("\n").split("\t") if log_style != "tier2" else line.split("\t")
            if len(parts) < 6 or "::" not in parts[0]:
                continue
            task, item_id = parts[0].split("::", 1)
            if task not in grouped:
                continue
            gold, pr, pn = int(parts[1]), int(parts[2]), int(parts[3])
            if pr == gold:
                ok_raw_map[task] += 1
            if pn == gold:
                ok_norm_map[task] += 1
            grouped[task].append({
                "id": item_id, "gold": gold, "pred_raw": pr, "pred_norm": pn,
                "raw": [float(x) for x in parts[4].split(",")],
                "norm": [float(x) for x in parts[5].split(",")],
            })
    finally:
        if hasattr(lines, "close"):
            lines.close()

    out: Dict[str, Dict[str, Any]] = {}
    tot_items = max(1, sum(len(v) for v in grouped.values()))
    for task, _ in task_specs:
        preds = grouped[task]
        n = len(preds)
        ok_r = ok_raw_map[task]
        ok_n = ok_norm_map[task]
        if log_style == "tier2":
            print(f"  [{task}] N={n} norm={100.0 * ok_n / n if n else 0:.2f}% raw={100.0 * ok_r / n if n else 0:.2f}% (batched, {dt:.1f}s total)")
        else:
            print(f"  [{task}] N={n} raw={ok_r}/{n} norm={ok_n}/{n} (batched, {dt:.1f}s total)")
        out[task] = {
            "task": task, "type": "mc", "n": n,
            "acc_raw": (ok_r / n) if n else 0.0, "acc_norm": (ok_n / n) if n else 0.0,
            "ok_raw": ok_r, "ok_norm": ok_n,
            "elapsed_sec": round(dt * (n / tot_items), 2), "preds": preds,
        }
    return out
