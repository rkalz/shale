#!/usr/bin/env python3
"""Generalist evaluation runner for Shale (ARC-Easy, PIQA, HellaSwag, GSM8K, MBPP).

Uses model-load-once CLI commands (--score-mc and --gen-batch) so hundreds of items
score cleanly without per-item process startup overhead.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rlvr"))
import verifiers as V  # noqa: E402

MC_TASKS = {
    "arc_easy": ("arc_easy_test_250.jsonl", "arc_easy_test.jsonl"),
    "piqa": ("piqa_valid_250.jsonl", "piqa_valid.jsonl"),
    "hellaswag": ("hellaswag_valid_250.jsonl", "hellaswag_valid.jsonl"),
}
GEN_TASKS = {
    "gsm8k": ("gsm8k_test_100.jsonl", "gsm8k_test.jsonl"),
    "mbpp": ("mbpp_test_100.jsonl", "mbpp_test.jsonl"),
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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
) -> Dict[str, Any]:
    rows = load_jsonl(data_path)
    in_tsv = tmp_dir / f"{task}_in.tsv"
    out_tsv = tmp_dir / f"{task}_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            parts = [str(r["id"]), str(r["gold_idx"]), V.escape_tsv(r["prompt"])]
            for c in r["choices"]:
                parts.append(V.escape_tsv(c))
            f.write("\t".join(parts) + "\n")

    cmd = [
        shale, "--score-mc", model, bpe, str(in_tsv), str(out_tsv),
        "--backend", backend, "--threads", str(threads),
    ]
    if ctx > 0:
        cmd += ["--ctx", str(ctx)]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"--score-mc failed for {task} (rc={proc.returncode}):\n{proc.stdout}")

    preds = []
    ok_raw = 0
    ok_norm = 0
    with out_tsv.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            item_id, gold_s, pr_s, pn_s, raw_csv, norm_csv = parts[:6]
            gold = int(gold_s)
            pr = int(pr_s)
            pn = int(pn_s)
            if pr == gold:
                ok_raw += 1
            if pn == gold:
                ok_norm += 1
            preds.append({
                "id": item_id, "gold": gold, "pred_raw": pr, "pred_norm": pn,
                "raw": [float(x) for x in raw_csv.split(",")],
                "norm": [float(x) for x in norm_csv.split(",")],
            })
    n = len(preds)
    summary_line = [ln for ln in proc.stdout.splitlines() if "[SCORE-MC]" in ln]
    print(f"  [{task}] " + (summary_line[-1] if summary_line else f"N={n} raw={ok_raw}/{n} norm={ok_norm}/{n}"))
    return {
        "task": task,
        "type": "mc",
        "n": n,
        "acc_raw": (ok_raw / n) if n else 0.0,
        "acc_norm": (ok_norm / n) if n else 0.0,
        "ok_raw": ok_raw,
        "ok_norm": ok_norm,
        "elapsed_sec": round(dt, 2),
        "preds": preds,
    }


def format_gsm8k_prompt(question: str, chat_fmt: bool) -> str:
    if chat_fmt:
        return f"Solve this math word problem step by step and end with '#### <number>'.\n\n{question}"
    return f"Question: {question}\nLet's solve this step by step and end with '#### <number>'.\nAnswer:"


def format_mbpp_prompt(prompt: str, test_list: List[str], chat_fmt: bool) -> str:
    hint = f"\nExample test: {test_list[0]}" if test_list else ""
    if chat_fmt:
        return f"Write a Python function to solve the following task. Return only valid Python code.\n\n{prompt}{hint}"
    return f"# Task: {prompt}{hint}\n```python\n"


def run_gen_task(
    shale: str,
    model: str,
    bpe: str,
    task: str,
    data_path: Path,
    backend: str,
    threads: int,
    tokens: int,
    ctx: int,
    chat_fmt: bool,
    tmp_dir: Path,
) -> Dict[str, Any]:
    rows = load_jsonl(data_path)
    by_id = {str(r["id"]): r for r in rows}
    in_tsv = tmp_dir / f"{task}_in.tsv"
    out_tsv = tmp_dir / f"{task}_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            if task == "gsm8k":
                p = format_gsm8k_prompt(r["question"], chat_fmt)
            else:
                p = format_mbpp_prompt(r["prompt"], r.get("test_list", []), chat_fmt)
            f.write(f"{r['id']}\t{V.escape_tsv(p)}\n")

    cmd = [
        shale, "--gen-batch", model, bpe, str(in_tsv), str(out_tsv),
        "--backend", backend, "--threads", str(threads),
        "--tokens", str(tokens), "--n-samples", "1", "--temp", "0.0",
    ]
    if chat_fmt:
        cmd.append("--chat-fmt")
    if ctx > 0:
        cmd += ["--ctx", str(ctx)]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"--gen-batch failed for {task} (rc={proc.returncode}):\n{proc.stdout}")

    items_out: List[Dict[str, Any]] = []
    with out_tsv.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            item_id, _k, ngen_s, comp_esc = parts[:4]
            comp = V.unescape_tsv(comp_esc)
            if task == "mbpp" and not chat_fmt and "```" not in comp:
                # Re-attach opening fence context if needed by extracting raw code
                comp = "```python\n" + comp
            items_out.append({"id": item_id, "n_gen": int(ngen_s), "completion": comp})

    ok = 0
    preds: List[Dict[str, Any]] = []
    if task == "gsm8k":
        for it in items_out:
            src = by_id[it["id"]]
            rew, ext, passed = V.verify_gsm8k(it["completion"], src["gold_number"])
            if passed:
                ok += 1
            preds.append({
                "id": it["id"], "passed": passed, "reward": rew,
                "gold": src["gold_number"], "extracted": ext, "n_gen": it["n_gen"],
                "completion_head": it["completion"][:240],
            })
    else:
        def _grade(it: Dict[str, Any]) -> Dict[str, Any]:
            src = by_id[it["id"]]
            rew, passed, reason = V.verify_python_mbpp(
                it["completion"], src.get("test_imports", []), src["test_list"], timeout_sec=3.0
            )
            return {
                "id": it["id"], "passed": passed, "reward": rew, "reason": reason,
                "n_gen": it["n_gen"], "completion_head": it["completion"][:240],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            preds = list(ex.map(_grade, items_out))
        ok = sum(1 for p in preds if p["passed"])

    n = len(preds)
    summary_line = [ln for ln in proc.stdout.splitlines() if "[GEN-BATCH]" in ln]
    print(f"  [{task}] acc={100.0 * ok / n if n else 0.0:.2f}% ({ok}/{n}) | " +
          (summary_line[-1] if summary_line else f"elapsed={dt:.2f}s"))
    return {
        "task": task,
        "type": "gen",
        "n": n,
        "acc": (ok / n) if n else 0.0,
        "ok": ok,
        "elapsed_sec": round(dt, 2),
        "preds": preds,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shale", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bpe", required=True)
    ap.add_argument("--eval-dir", default=r"F:\shale-data\evals")
    ap.add_argument("--suite", choices=["fast", "full"], default="fast")
    ap.add_argument("--tasks", default="arc_easy,piqa,hellaswag,gsm8k,mbpp")
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chat-fmt", action="store_true", help="Use chat formatting on generation tasks (GSM8K/MBPP)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    idx_file = 0 if args.suite == "fast" else 1
    results: Dict[str, Any] = {
        "model": args.model,
        "bpe": args.bpe,
        "suite": args.suite,
        "backend": args.backend,
        "threads": args.threads,
        "chat_fmt_gen": bool(args.chat_fmt),
        "tasks": {},
    }

    print(f"[EVAL] Model={args.model} | suite={args.suite} | backend={args.backend} | threads={args.threads} | chat_fmt_gen={args.chat_fmt}")
    with tempfile.TemporaryDirectory(prefix="shale_geval_") as td:
        tmp_dir = Path(td)
        for t in tasks:
            if t in MC_TASKS:
                p = eval_dir / MC_TASKS[t][idx_file]
                results["tasks"][t] = run_mc_task(
                    args.shale, args.model, args.bpe, t, p,
                    args.backend, args.threads, args.ctx, tmp_dir,
                )
            elif t in GEN_TASKS:
                p = eval_dir / GEN_TASKS[t][idx_file]
                results["tasks"][t] = run_gen_task(
                    args.shale, args.model, args.bpe, t, p,
                    args.backend, args.threads, args.tokens, args.ctx, args.chat_fmt, tmp_dir,
                )
            else:
                print(f"  [WARN] Unknown task '{t}', skipping.")

    print("\n| Task | N | Primary Metric | Raw / Detail |")
    print("|---|---:|---:|---:|")
    for t, res in results["tasks"].items():
        if res["type"] == "mc":
            print(f"| {t} | {res['n']} | {100.0 * res['acc_norm']:.2f}% (acc_norm) | {100.0 * res['acc_raw']:.2f}% ({res['ok_raw']}/{res['n']}) |")
        else:
            print(f"| {t} | {res['n']} | {100.0 * res['acc']:.2f}% ({res['ok']}/{res['n']}) | {res['elapsed_sec']:.1f}s |")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
