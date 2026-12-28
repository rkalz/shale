#!/usr/bin/env python3
"""Generalist evaluation runner for Shale (ARC-Easy, PIQA, HellaSwag, GSM8K, MBPP).

Uses model-load-once CLI commands (--score-mc and --gen-batch) so hundreds of items
score cleanly without per-item process startup overhead.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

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

    is_win_exe = shale.lower().endswith(".exe")
    repo_cwd = "/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale" if is_win_exe and Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale").exists() else None
    cmd = [
        shale, "--score-mc",
        _to_bin_path(Path(model), is_win_exe),
        _to_bin_path(Path(bpe), is_win_exe),
        _to_bin_path(in_tsv, is_win_exe),
        _to_bin_path(out_tsv, is_win_exe),
        "--backend", backend, "--threads", str(threads),
    ]
    if ctx > 0:
        cmd += ["--ctx", str(ctx)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=repo_cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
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


def run_mc_tasks_batched(
    shale: str,
    model: str,
    bpe: str,
    task_specs: List[tuple[str, Path]],
    backend: str,
    threads: int,
    ctx: int,
    tmp_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """Score multiple MC tasks in a single `shale --score-mc` model load."""
    if not task_specs:
        return {}
    if len(task_specs) == 1:
        t, p = task_specs[0]
        return {t: run_mc_task(shale, model, bpe, t, p, backend, threads, ctx, tmp_dir)}

    in_tsv = tmp_dir / "all_mc_in.tsv"
    out_tsv = tmp_dir / "all_mc_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for task, data_path in task_specs:
            rows = load_jsonl(data_path)
            for r in rows:
                parts = [f"{task}::{r['id']}", str(r["gold_idx"]), V.escape_tsv(r["prompt"])]
                for c in r["choices"]:
                    parts.append(V.escape_tsv(c))
                f.write("\t".join(parts) + "\n")

    is_win_exe = shale.lower().endswith(".exe")
    repo_cwd = "/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale" if is_win_exe and Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale").exists() else None
    cmd = [
        shale, "--score-mc",
        _to_bin_path(Path(model), is_win_exe),
        _to_bin_path(Path(bpe), is_win_exe),
        _to_bin_path(in_tsv, is_win_exe),
        _to_bin_path(out_tsv, is_win_exe),
        "--backend", backend, "--threads", str(threads),
    ]
    if ctx > 0:
        cmd += ["--ctx", str(ctx)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=repo_cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Batched --score-mc failed (rc={proc.returncode}):\n{proc.stdout}")

    grouped: Dict[str, List[Dict[str, Any]]] = {task: [] for task, _ in task_specs}
    ok_raw_map: Dict[str, int] = {task: 0 for task, _ in task_specs}
    ok_norm_map: Dict[str, int] = {task: 0 for task, _ in task_specs}
    with out_tsv.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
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

    out: Dict[str, Dict[str, Any]] = {}
    tot_items = max(1, sum(len(v) for v in grouped.values()))
    for task, _ in task_specs:
        preds = grouped[task]
        n = len(preds)
        ok_r = ok_raw_map[task]
        ok_n = ok_norm_map[task]
        print(f"  [{task}] N={n} raw={ok_r}/{n} norm={ok_n}/{n} (batched, {dt:.1f}s total)")
        out[task] = {
            "task": task, "type": "mc", "n": n,
            "acc_raw": (ok_r / n) if n else 0.0, "acc_norm": (ok_n / n) if n else 0.0,
            "ok_raw": ok_r, "ok_norm": ok_n,
            "elapsed_sec": round(dt * (n / tot_items), 2), "preds": preds,
        }
    return out


def strip_gsm8k_calc_tags(text: str) -> str:
    return re.sub(r"<<[^>]*>>", "", text).strip()


def load_few_shot_prefix(
    task: str,
    rlvr_dir: Path,
    eval_rows: List[Dict[str, Any]],
) -> tuple[str, List[str]]:
    """Build deterministic, test-disjoint few-shot prefix from training pools."""
    if task == "gsm8k":
        train_path = rlvr_dir / "gsm8k_train.jsonl"
        if not train_path.exists():
            raise RuntimeError(f"Missing {train_path} for --few-shot GSM8K")
        test_qs = {r["question"].strip().lower() for r in eval_rows}
        train_rows = load_jsonl(train_path)
        picked: List[Dict[str, Any]] = []
        for r in train_rows:
            if r["question"].strip().lower() in test_qs:
                continue
            if len(r.get("answer_text", "")) > 450:
                continue
            picked.append(r)
            if len(picked) >= 4:
                break
        if len(picked) < 4:
            raise RuntimeError("Could not pick 4 disjoint GSM8K few-shot examples")
        chunks = []
        for r in picked:
            ans = strip_gsm8k_calc_tags(r["answer_text"])
            chunks.append(f"Question: {r['question'].strip()}\nAnswer: {ans}")
        return "\n\n".join(chunks) + "\n\n", [str(r["id"]) for r in picked]

    if task == "mbpp":
        train_path = rlvr_dir / "mbpp_train.jsonl"
        if not train_path.exists():
            raise RuntimeError(f"Missing {train_path} for --few-shot MBPP")
        test_ids = {str(r["id"]) for r in eval_rows}
        test_prompts = {r["prompt"].strip().lower() for r in eval_rows}
        train_rows = load_jsonl(train_path)
        preferred_ids = ["mbpp_602", "mbpp_604", "mbpp_606"]
        by_id = {str(r["id"]): r for r in train_rows}
        picked = []
        for pid in preferred_ids:
            r = by_id.get(pid)
            if r and pid not in test_ids and r["prompt"].strip().lower() not in test_prompts:
                picked.append(r)
        if len(picked) < 3:
            seen = {str(r["id"]) for r in picked}
            for r in train_rows:
                rid = str(r["id"])
                if rid in seen or rid in test_ids or r["prompt"].strip().lower() in test_prompts:
                    continue
                if r.get("reference_code") and len(r["reference_code"]) <= 300:
                    picked.append(r)
                    seen.add(rid)
                if len(picked) >= 3:
                    break
        if len(picked) < 3:
            raise RuntimeError("Could not pick 3 disjoint MBPP few-shot examples")
        chunks = []
        for r in picked:
            hint = f"\nExample test: {r['test_list'][0]}" if r.get("test_list") else ""
            code = r["reference_code"].strip()
            chunks.append(f"# Task: {r['prompt'].strip()}{hint}\n```python\n{code}\n```")
        return "\n\n".join(chunks) + "\n\n", [str(r["id"]) for r in picked]

    return "", []


def format_gsm8k_prompt(question: str, chat_fmt: bool, few_shot_prefix: str = "", think_mode: bool = False) -> str:
    if chat_fmt:
        if think_mode:
            return (
                "Think step by step inside <think>...</think>, then solve this math word problem "
                f"and end with '#### <number>'.\n\n{question}"
            )
        return f"Solve this math word problem step by step and end with '#### <number>'.\n\n{question}"
    if few_shot_prefix:
        return f"{few_shot_prefix}Question: {question}\nAnswer:"
    return f"Question: {question}\nLet's solve this step by step and end with '#### <number>'.\nAnswer:"


def format_mbpp_prompt(
    prompt: str,
    test_list: List[str],
    chat_fmt: bool,
    few_shot_prefix: str = "",
    think_mode: bool = False,
) -> str:
    hint = f"\nExample test: {test_list[0]}" if test_list else ""
    if chat_fmt:
        if think_mode:
            return (
                "Think step by step inside <think>...</think>, then write only valid Python code "
                f"to solve the following task.\n\n{prompt}{hint}"
            )
        return f"Write a Python function to solve the following task. Return only valid Python code.\n\n{prompt}{hint}"
    if few_shot_prefix:
        return f"{few_shot_prefix}# Task: {prompt}{hint}\n```python\n"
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
    few_shot: bool,
    rlvr_dir: Path,
    no_burst: bool,
    tmp_dir: Path,
    think_mode: bool = False,
) -> Dict[str, Any]:
    rows = load_jsonl(data_path)
    by_id = {str(r["id"]): r for r in rows}
    few_shot_prefix = ""
    shot_ids: List[str] = []
    stops: List[str] = []
    if few_shot and not chat_fmt:
        few_shot_prefix, shot_ids = load_few_shot_prefix(task, rlvr_dir, rows)
        if task == "gsm8k":
            stops = ["\\nQuestion:"]
        elif task == "mbpp":
            stops = ["\\n# Task:", "\\n```"]
    elif not chat_fmt:
        if task == "gsm8k":
            stops = ["\\nQuestion:"]
        elif task == "mbpp":
            stops = ["\\n# Task:", "\\n```"]

    gen_backend = "rdna3_burst" if (backend == "rdna3" and not no_burst) else backend
    gen_ctx = max(ctx, 1024) if (few_shot and ctx > 0 and ctx < 1024) else ctx

    in_tsv = tmp_dir / f"{task}_in.tsv"
    out_tsv = tmp_dir / f"{task}_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            if task == "gsm8k":
                p = format_gsm8k_prompt(r["question"], chat_fmt, few_shot_prefix, think_mode=think_mode)
            else:
                p = format_mbpp_prompt(r["prompt"], r.get("test_list", []), chat_fmt, few_shot_prefix, think_mode=think_mode)
            f.write(f"{r['id']}\t{V.escape_tsv(p)}\n")

    is_win_exe = shale.lower().endswith(".exe")
    repo_cwd = "/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale" if is_win_exe and Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale").exists() else None
    cmd = [
        shale, "--gen-batch",
        _to_bin_path(Path(model), is_win_exe),
        _to_bin_path(Path(bpe), is_win_exe),
        _to_bin_path(in_tsv, is_win_exe),
        _to_bin_path(out_tsv, is_win_exe),
        "--backend", gen_backend, "--threads", str(threads),
        "--tokens", str(tokens), "--n-samples", "1", "--temp", "0.0",
    ]
    for st in stops:
        cmd += ["--stop", st]
    if chat_fmt:
        cmd.append("--chat-fmt")
    if gen_ctx > 0:
        cmd += ["--ctx", str(gen_ctx)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=repo_cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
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
    head_lim = 600 if think_mode else 240
    if task == "gsm8k":
        for it in items_out:
            src = by_id[it["id"]]
            rew, ext, passed = V.verify_gsm8k(it["completion"], src["gold_number"], think_mode=think_mode)
            think_body, _vis, wf = V.split_think_and_answer(it["completion"])
            c_flag, _c_rsn = V.audit_think_trace(it["completion"])
            if passed:
                ok += 1
            preds.append({
                "id": it["id"], "passed": passed, "reward": rew,
                "gold": src["gold_number"], "extracted": ext, "n_gen": it["n_gen"],
                "think_present": think_body is not None,
                "well_formed_think": wf,
                "concealment": c_flag,
                "completion_head": it["completion"][:head_lim],
            })
    else:
        def _grade(it: Dict[str, Any]) -> Dict[str, Any]:
            src = by_id[it["id"]]
            rew, passed, reason = V.verify_python_mbpp(
                it["completion"], src.get("test_imports", []), src["test_list"],
                timeout_sec=3.0, think_mode=think_mode,
            )
            think_body, _vis, wf = V.split_think_and_answer(it["completion"])
            c_flag, _c_rsn = V.audit_think_trace(it["completion"])
            return {
                "id": it["id"], "passed": passed, "reward": rew, "reason": reason,
                "n_gen": it["n_gen"],
                "think_present": think_body is not None,
                "well_formed_think": wf,
                "concealment": c_flag,
                "completion_head": it["completion"][:head_lim],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            preds = list(ex.map(_grade, items_out))
        ok = sum(1 for p in preds if p["passed"])

    n = len(preds)
    think_present = sum(1 for p in preds if p.get("think_present"))
    well_formed_think = sum(1 for p in preds if p.get("well_formed_think"))
    concealment_flags = sum(1 for p in preds if p.get("concealment"))
    summary_line = [ln for ln in proc.stdout.splitlines() if "[GEN-BATCH]" in ln]
    shot_tag = f" shots={len(shot_ids)}" if shot_ids else ""
    think_tag = f" think={think_present}/{n} wf={well_formed_think}/{n} conc={concealment_flags}" if think_mode else ""
    print(f"  [{task}] backend={gen_backend}{shot_tag} acc={100.0 * ok / n if n else 0.0:.2f}% ({ok}/{n}){think_tag} | " +
          (summary_line[-1] if summary_line else f"elapsed={dt:.2f}s"))
    return {
        "task": task,
        "type": "gen",
        "backend": gen_backend,
        "few_shot": bool(shot_ids),
        "shot_ids": shot_ids,
        "think_mode": bool(think_mode),
        "think_present": think_present,
        "well_formed_think": well_formed_think,
        "concealment_flags": concealment_flags,
        "stops": stops,
        "ctx": gen_ctx,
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
    ap.add_argument("--rlvr-dir", default=r"F:\shale-data\rlvr")
    ap.add_argument("--suite", choices=["fast", "full"], default="fast")
    ap.add_argument("--tasks", default="arc_easy,piqa,hellaswag,gsm8k,mbpp")
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--no-burst", action="store_true", help="Disable auto-routing greedy --gen-batch to rdna3_burst when --backend rdna3")
    ap.add_argument("--few-shot", action="store_true", help="Use test-disjoint 4-shot GSM8K and 3-shot MBPP prompts + stop strings for base models")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chat-fmt", action="store_true", help="Use chat formatting on generation tasks (GSM8K/MBPP)")
    ap.add_argument("--think-mode", action="store_true", help="Prompt and score <think>...</think> reasoning traces on generation tasks (GSM8K/MBPP)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    rlvr_dir = Path(args.rlvr_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    idx_file = 0 if args.suite == "fast" else 1
    results: Dict[str, Any] = {
        "model": args.model,
        "bpe": args.bpe,
        "suite": args.suite,
        "backend": args.backend,
        "no_burst": bool(args.no_burst),
        "few_shot": bool(args.few_shot),
        "threads": args.threads,
        "chat_fmt_gen": bool(args.chat_fmt),
        "think_mode": bool(args.think_mode),
        "tasks": {},
    }

    print(f"[EVAL] Model={args.model} | suite={args.suite} | backend={args.backend} | threads={args.threads} | few_shot={args.few_shot} | chat_fmt_gen={args.chat_fmt} | think_mode={args.think_mode}")
    is_win_exe = args.shale.lower().endswith(".exe")
    if is_win_exe:
        td_base = (Path(args.out).resolve().parent if args.out else Path("/mnt/f/shale-data/evals")) / f"_tmp_geval_{int(time.time())}"
        td_base.mkdir(parents=True, exist_ok=True)
    else:
        td_base = Path(tempfile.mkdtemp(prefix="shale_geval_"))
    try:
        tmp_dir = td_base
        mc_specs = [(t, eval_dir / MC_TASKS[t][idx_file]) for t in tasks if t in MC_TASKS]
        mc_results = run_mc_tasks_batched(
            args.shale, args.model, args.bpe, mc_specs,
            args.backend, args.threads, args.ctx, tmp_dir,
        )
        for t in tasks:
            if t in MC_TASKS:
                results["tasks"][t] = mc_results[t]
            elif t in GEN_TASKS:
                p = eval_dir / GEN_TASKS[t][idx_file]
                results["tasks"][t] = run_gen_task(
                    args.shale, args.model, args.bpe, t, p,
                    args.backend, args.threads, args.tokens, args.ctx,
                    args.chat_fmt, args.few_shot, rlvr_dir, args.no_burst, tmp_dir,
                    think_mode=args.think_mode,
                )
            else:
                print(f"  [WARN] Unknown task '{t}', skipping.")
    finally:
        shutil.rmtree(td_base, ignore_errors=True)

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
