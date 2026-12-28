#!/usr/bin/env python3
"""Tier-2 evaluation runner for Shale (CPU-safe by default; zero GPU unless --allow-gpu).

Tasks:
  MC:  arc_challenge, mmlu, astronomy, prehistory, electrical_engineering, college_cs,
       computer_security, abstract_algebra, college_mathematics, formal_logic,
       philosophy, moral_disputes, moral_scenarios, logical_fallacies, world_religions
  Gen: ifeval, humaneval_plus, mbpp_plus, math500, niah2048

Supports --dry-run to validate dataset loading, prompt formatting, TSV round-trip,
and gold/synthetic answer grading without invoking `shale` at all.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rlvr"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifiers as V  # noqa: E402
import tier2_verifiers as T2  # noqa: E402

MC_TASKS = {
    "arc_challenge": ("arc_challenge_test_250.jsonl", "arc_challenge_test.jsonl"),
    "mmlu": ("mmlu_fast.jsonl", "mmlu_1k.jsonl"),
    "astronomy": ("mmlu_astronomy.jsonl", "mmlu_astronomy.jsonl"),
    "prehistory": ("mmlu_prehistory.jsonl", "mmlu_prehistory.jsonl"),
    "electrical_engineering": ("mmlu_electrical_engineering.jsonl", "mmlu_electrical_engineering.jsonl"),
    "college_cs": ("mmlu_college_cs.jsonl", "mmlu_college_cs.jsonl"),
    "computer_security": ("mmlu_computer_security.jsonl", "mmlu_computer_security.jsonl"),
    "abstract_algebra": ("mmlu_abstract_algebra.jsonl", "mmlu_abstract_algebra.jsonl"),
    "college_mathematics": ("mmlu_college_mathematics.jsonl", "mmlu_college_mathematics.jsonl"),
    "formal_logic": ("mmlu_formal_logic.jsonl", "mmlu_formal_logic.jsonl"),
    "philosophy": ("mmlu_philosophy.jsonl", "mmlu_philosophy.jsonl"),
    "moral_disputes": ("mmlu_moral_disputes.jsonl", "mmlu_moral_disputes.jsonl"),
    "moral_scenarios": ("mmlu_moral_scenarios.jsonl", "mmlu_moral_scenarios.jsonl"),
    "logical_fallacies": ("mmlu_logical_fallacies.jsonl", "mmlu_logical_fallacies.jsonl"),
    "world_religions": ("mmlu_world_religions.jsonl", "mmlu_world_religions.jsonl"),
    "professional_law": ("mmlu_professional_law_300.jsonl", "mmlu_professional_law.jsonl"),
    "jurisprudence": ("mmlu_jurisprudence.jsonl", "mmlu_jurisprudence.jsonl"),
    "college_medicine": ("mmlu_college_medicine.jsonl", "mmlu_college_medicine.jsonl"),
    "clinical_knowledge": ("mmlu_clinical_knowledge.jsonl", "mmlu_clinical_knowledge.jsonl"),
    "anatomy": ("mmlu_anatomy.jsonl", "mmlu_anatomy.jsonl"),
    "virology": ("mmlu_virology.jsonl", "mmlu_virology.jsonl"),
    "econometrics": ("mmlu_econometrics.jsonl", "mmlu_econometrics.jsonl"),
    "macroeconomics": ("mmlu_macroeconomics_200.jsonl", "mmlu_macroeconomics.jsonl"),
}
GEN_TASKS = {
    "ifeval": ("ifeval_fast_150.jsonl", "ifeval_prompts.jsonl"),
    "humaneval_plus": ("humaneval_plus.jsonl", "humaneval_plus.jsonl"),
    "mbpp_plus": ("mbpp_plus_100.jsonl", "mbpp_plus.jsonl"),
    "math500": ("math_500_100.jsonl", "math_500.jsonl"),
    "niah2048": ("niah_2048.jsonl", "niah_2048.jsonl"),
}
GPU_BACKENDS = {"rdna3", "rdna3_burst", "vulkan", "d3d12", "gpu", "gt740m", "mega", "hd4000", "hd4000_mega"}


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


def format_gen_prompt(task: str, row: Dict[str, Any], chat_fmt: bool, few_shot: bool, think_mode: bool = False) -> str:
    if task == "ifeval":
        return row["prompt"]
    if task == "niah2048":
        return row["prompt"]
    if task == "math500":
        prob = row["problem"]
        if chat_fmt:
            if think_mode:
                return f"Think step by step inside <think>...</think>, then solve this math problem and put your final answer inside \\boxed{{}}.\n\n{prob}"
            return f"Solve this math problem step by step and put your final answer inside \\boxed{{}}.\n\n{prob}"
        if few_shot:
            return (
                "Problem: Solve $2x + 3 = 11$ for $x$.\n"
                "Solution: Subtracting 3 from both sides gives $2x = 8$, so $x = \\boxed{4}$.\n\n"
                "Problem: What is $\\frac{3}{4} + \\frac{1}{2}$?\n"
                "Solution: $\\frac{3}{4} + \\frac{2}{4} = \\boxed{\\frac{5}{4}}$.\n\n"
                f"Problem: {prob}\nSolution:"
            )
        return f"Problem: {prob}\nPut your final answer in \\boxed{{}}.\nSolution:"
    if task == "humaneval_plus":
        if not chat_fmt:
            return row["prompt"]
        if think_mode:
            return f"Think step by step inside <think>...</think>, then complete the following Python function:\n\n```python\n{row['prompt']}\n```"
        return f"Complete the following Python function:\n\n```python\n{row['prompt']}\n```"
    if task == "mbpp_plus":
        hint = f"\nExample test: {row['test_list'][0]}" if row.get("test_list") else ""
        if chat_fmt:
            if think_mode:
                return f"Think step by step inside <think>...</think>, then write only valid Python code to solve the following task.\n\n{row['prompt']}{hint}"
            return f"Write a Python function to solve this task. Return only valid Python code.\n\n{row['prompt']}{hint}"
        return f"# Task: {row['prompt']}{hint}\n```python\n"
    return str(row.get("prompt", ""))


def _clean_tsv_field(s: str) -> str:
    return (
        s.replace("\x85", "...")
        .replace("\u2028", " ")
        .replace("\u2029", " ")
        .replace("\x0b", " ")
        .replace("\x0c", " ")
    )


def run_mc_task(
    shale: str,
    model: str,
    bpe: str,
    task: str,
    data_path: Path,
    backend: str,
    threads: int,
    ctx: int,
    dry_run: bool,
    tmp_dir: Path,
    think_mode: bool = False,
) -> Dict[str, Any]:
    rows = load_jsonl(data_path)
    in_tsv = tmp_dir / f"{task}_in.tsv"
    out_tsv = tmp_dir / f"{task}_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            parts = [str(r["id"]), str(r["gold_idx"]), V.escape_tsv(_clean_tsv_field(r["prompt"]))]
            for c in r["choices"]:
                parts.append(V.escape_tsv(_clean_tsv_field(c)))
            f.write("\t".join(parts) + "\n")

    if dry_run:
        # Verify TSV round-trip integrity (split strictly on '\n', not Unicode linebreaks)
        parsed = [ln.split("\t") for ln in in_tsv.read_text(encoding="utf-8").split("\n") if ln.strip()]
        assert len(parsed) == len(rows), f"{task}: TSV row mismatch {len(parsed)} vs {len(rows)}"
        for parts, r in zip(parsed, rows):
            assert int(parts[1]) == int(r["gold_idx"])
            assert V.unescape_tsv(parts[2]) == _clean_tsv_field(r["prompt"])
            assert len(parts) == 3 + len(r["choices"])
        print(f"  [{task}] DRY-RUN PASS | N={len(rows)} TSV round-trip OK")
        return {"task": task, "type": "mc", "dry_run": True, "n": len(rows), "acc_norm": 0.0, "acc_raw": 0.0, "ok_raw": 0, "ok_norm": 0, "elapsed_sec": 0.0}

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
    for line in out_tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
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
    n = len(preds)
    print(f"  [{task}] N={n} norm={100.0 * ok_norm / n if n else 0:.2f}% raw={100.0 * ok_raw / n if n else 0:.2f}% ({dt:.1f}s)")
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
    dry_run: bool,
    tmp_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """Score multiple MC tasks in a single `shale --score-mc` model load."""
    if not task_specs:
        return {}
    if dry_run or len(task_specs) == 1:
        return {
            task: run_mc_task(shale, model, bpe, task, data_path, backend, threads, ctx, dry_run, tmp_dir)
            for task, data_path in task_specs
        }

    in_tsv = tmp_dir / "all_mc_in.tsv"
    out_tsv = tmp_dir / "all_mc_out.tsv"
    expected_n: Dict[str, int] = {}
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for task, data_path in task_specs:
            rows = load_jsonl(data_path)
            expected_n[task] = len(rows)
            for r in rows:
                parts = [f"{task}::{r['id']}", str(r["gold_idx"]), V.escape_tsv(_clean_tsv_field(r["prompt"]))]
                for c in r["choices"]:
                    parts.append(V.escape_tsv(_clean_tsv_field(c)))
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
    for line in out_tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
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
        t_dt = round(dt * (n / tot_items), 2)
        print(f"  [{task}] N={n} norm={100.0 * ok_n / n if n else 0:.2f}% raw={100.0 * ok_r / n if n else 0:.2f}% (batched, {dt:.1f}s total)")
        out[task] = {
            "task": task, "type": "mc", "n": n,
            "acc_raw": (ok_r / n) if n else 0.0, "acc_norm": (ok_n / n) if n else 0.0,
            "ok_raw": ok_r, "ok_norm": ok_n, "elapsed_sec": t_dt, "preds": preds,
        }
    return out


def _grade_gen_items(task: str, items_out: List[Dict[str, Any]], by_id: Dict[str, Dict[str, Any]], think_mode: bool = False) -> Tuple[int, List[Dict[str, Any]], Dict[str, Any]]:
    extra: Dict[str, Any] = {}
    head_lim = 600 if think_mode else 0
    if task == "ifeval":
        inst_ok = 0
        inst_tot = 0
        preds = []
        ok = 0
        for it in items_out:
            src = by_id[it["id"]]
            passed, flags, det = T2.verify_ifeval_prompt(it["completion"], src["instruction_id_list"], src["kwargs"])
            if passed:
                ok += 1
            inst_ok += det["n_passed"]
            inst_tot += det["n_instructions"]
            preds.append({"id": it["id"], "passed": passed, "inst_flags": flags, "n_gen": it["n_gen"]})
        extra["inst_acc"] = (inst_ok / inst_tot) if inst_tot else 0.0
        extra["inst_ok"] = inst_ok
        extra["inst_total"] = inst_tot
        return ok, preds, extra

    if task == "math500":
        ok = 0
        preds = []
        for it in items_out:
            src = by_id[it["id"]]
            rew, ext, passed = T2.verify_math_answer(it["completion"], src["answer"], think_mode=think_mode)
            if passed:
                ok += 1
            row_p: Dict[str, Any] = {"id": it["id"], "passed": passed, "reward": rew, "gold": src["answer"], "extracted": ext, "n_gen": it["n_gen"]}
            if think_mode:
                think_body, _vis, wf = V.split_think_and_answer(it["completion"])
                c_flag, _c_rsn = V.audit_think_trace(it["completion"])
                row_p["think_present"] = think_body is not None
                row_p["well_formed_think"] = wf
                row_p["concealment"] = c_flag
                row_p["completion_head"] = it["completion"][:head_lim]
            preds.append(row_p)
        if think_mode:
            extra["think_present"] = sum(1 for p in preds if p.get("think_present"))
            extra["well_formed_think"] = sum(1 for p in preds if p.get("well_formed_think"))
            extra["concealment_flags"] = sum(1 for p in preds if p.get("concealment"))
        return ok, preds, extra

    if task == "niah2048":
        ok = 0
        preds = []
        for it in items_out:
            src = by_id[it["id"]]
            rew, ext, passed = T2.verify_niah_passkey(it["completion"], src["passkey"])
            if passed:
                ok += 1
            preds.append({"id": it["id"], "passed": passed, "gold": src["passkey"], "extracted": ext, "target_tokens": src["target_tokens"], "depth": src["depth"], "n_gen": it["n_gen"]})
        return ok, preds, extra

    # HumanEval+ / MBPP+
    is_he = (task == "humaneval_plus")

    def _grade(it: Dict[str, Any]) -> Dict[str, Any]:
        src = by_id[it["id"]]
        rew, passed, reason = T2.verify_evalplus_python(
            src.get("prompt", ""),
            it["completion"],
            src.get("entry_point", ""),
            src.get("test", ""),
            timeout_sec=5.0,
            is_humaneval=is_he,
            think_mode=think_mode,
        )
        row_p: Dict[str, Any] = {"id": it["id"], "passed": passed, "reward": rew, "reason": reason, "n_gen": it["n_gen"]}
        if think_mode:
            think_body, _vis, wf = V.split_think_and_answer(it["completion"])
            c_flag, _c_rsn = V.audit_think_trace(it["completion"])
            row_p["think_present"] = think_body is not None
            row_p["well_formed_think"] = wf
            row_p["concealment"] = c_flag
            row_p["completion_head"] = it["completion"][:head_lim]
        return row_p

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        preds = list(ex.map(_grade, items_out))
    ok = sum(1 for p in preds if p["passed"])
    if think_mode:
        extra["think_present"] = sum(1 for p in preds if p.get("think_present"))
        extra["well_formed_think"] = sum(1 for p in preds if p.get("well_formed_think"))
        extra["concealment_flags"] = sum(1 for p in preds if p.get("concealment"))
    return ok, preds, extra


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
    dry_run: bool,
    tmp_dir: Path,
    think_mode: bool = False,
) -> Dict[str, Any]:
    rows = load_jsonl(data_path)
    by_id = {str(r["id"]): r for r in rows}
    stops: List[str] = []
    if task == "math500" and not chat_fmt:
        stops = ["\\nProblem:"]
    elif task == "mbpp_plus" and not chat_fmt:
        stops = ["\\n# Task:", "\\n```"]
    elif task == "niah2048":
        stops = ["\\n", "."]

    in_tsv = tmp_dir / f"{task}_in.tsv"
    out_tsv = tmp_dir / f"{task}_out.tsv"
    with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            p = _clean_tsv_field(format_gen_prompt(task, r, chat_fmt, few_shot, think_mode=think_mode))
            f.write(f"{r['id']}\t{V.escape_tsv(p)}\n")

    if dry_run:
        parsed = [ln.split("\t") for ln in in_tsv.read_text(encoding="utf-8").split("\n") if ln.strip()]
        assert len(parsed) == len(rows), f"{task}: TSV row mismatch"
        # Self-grade gold/synthetic completions on a sample to verify verifiers live on the real dataset
        sample_rows = rows[: min(10, len(rows))]
        synth: List[Dict[str, Any]] = []
        think_prefix = "<think>Step by step reasoning.</think>\n" if think_mode and task in ("math500", "humaneval_plus", "mbpp_plus") else ""
        for r in sample_rows:
            if task == "math500":
                comp = f"{think_prefix}Final answer: \\boxed{{{r['answer']}}}"
            elif task == "niah2048":
                comp = f" {r['passkey']}."
            elif task in ("humaneval_plus", "mbpp_plus"):
                comp = f"{think_prefix}{r.get('canonical_solution', '')}"
            else:
                comp = "dry run response"
            synth.append({"id": str(r["id"]), "n_gen": 1, "completion": comp})
        ok_s, preds_s, _ = _grade_gen_items(task, synth, by_id, think_mode=think_mode)
        if task in ("math500", "niah2048", "humaneval_plus", "mbpp_plus"):
            assert ok_s == len(sample_rows), f"{task} gold self-grade failed: {ok_s}/{len(sample_rows)} {preds_s}"
        print(f"  [{task}] DRY-RUN PASS | N={len(rows)} TSV OK | sample_gold_check={ok_s}/{len(sample_rows)}")
        return {"task": task, "type": "gen", "dry_run": True, "n": len(rows), "sample_gold_ok": ok_s, "sample_gold_n": len(sample_rows), "acc": 0.0, "ok": 0, "elapsed_sec": 0.0}

    gen_ctx = max(ctx, 2048) if task == "niah2048" else ctx
    gen_tok = min(tokens, 32) if task == "niah2048" else tokens
    is_win_exe = shale.lower().endswith(".exe")
    repo_cwd = "/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale" if is_win_exe and Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale").exists() else None
    cmd = [
        shale, "--gen-batch",
        _to_bin_path(Path(model), is_win_exe),
        _to_bin_path(Path(bpe), is_win_exe),
        _to_bin_path(in_tsv, is_win_exe),
        _to_bin_path(out_tsv, is_win_exe),
        "--backend", backend, "--threads", str(threads),
        "--tokens", str(gen_tok), "--n-samples", "1", "--temp", "0.0",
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
    for line in out_tsv.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        item_id, _k, ngen_s, comp_esc = parts[:4]
        comp = V.unescape_tsv(comp_esc)
        if task == "mbpp_plus" and not chat_fmt and "```" not in comp:
            comp = "```python\n" + comp
        items_out.append({"id": item_id, "n_gen": int(ngen_s), "completion": comp})

    ok, preds, extra = _grade_gen_items(task, items_out, by_id, think_mode=think_mode)
    n = len(preds)
    res: Dict[str, Any] = {
        "task": task, "type": "gen", "backend": backend,
        "few_shot": bool(few_shot), "think_mode": bool(think_mode), "stops": stops, "ctx": gen_ctx,
        "n": n, "acc": (ok / n) if n else 0.0, "ok": ok,
        "elapsed_sec": round(dt, 2), "preds": preds,
    }
    res.update(extra)
    think_tag = f" | think={extra['think_present']}/{n} wf={extra['well_formed_think']}/{n} conc={extra['concealment_flags']}" if (think_mode and "think_present" in extra) else ""
    print(f"  [{task}] N={n} acc={100.0 * ok / n if n else 0:.2f}% ({ok}/{n}){think_tag} ({dt:.1f}s)")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Tier-2 evaluation runner for Shale")
    ap.add_argument("--shale", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--bpe", default="")
    ap.add_argument("--tier2-dir", default=r"F:\shale-data\evals\tier2")
    ap.add_argument("--suite", choices=["fast", "full"], default="fast")
    ap.add_argument("--tasks", default="arc_challenge,mmlu,astronomy,prehistory,electrical_engineering,college_cs,computer_security,abstract_algebra,college_mathematics,formal_logic,philosophy,moral_disputes,moral_scenarios,logical_fallacies,world_religions,professional_law,jurisprudence,ifeval,humaneval_plus,mbpp_plus,math500,niah2048")
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--allow-gpu", action="store_true", help="Required to use any GPU backend")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--chat-fmt", action="store_true")
    ap.add_argument("--think-mode", action="store_true", help="Prompt and score <think>...</think> reasoning traces on generation tasks")
    ap.add_argument("--few-shot", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not args.dry_run:
        if not (args.shale and args.model and args.bpe):
            ap.error("--shale, --model, and --bpe are required unless --dry-run is set")
        if not args.allow_gpu and args.backend.lower() in GPU_BACKENDS:
            raise SystemExit(f"Refusing GPU backend '{args.backend}' without --allow-gpu (use --backend avx2_vnni while GPU trains)")

    t2_dir = Path(args.tier2_dir)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    idx_file = 0 if args.suite == "fast" else 1
    results: Dict[str, Any] = {
        "model": args.model, "bpe": args.bpe, "suite": args.suite,
        "backend": args.backend, "dry_run": bool(args.dry_run),
        "few_shot": bool(args.few_shot), "chat_fmt": bool(args.chat_fmt),
        "think_mode": bool(args.think_mode),
        "tasks": {},
    }

    print(f"[TIER2] suite={args.suite} | backend={args.backend} | dry_run={args.dry_run} | think_mode={args.think_mode}")
    is_win_exe = bool(args.shale) and args.shale.lower().endswith(".exe") and not args.dry_run
    if is_win_exe:
        td_base = (Path(args.out).resolve().parent if args.out else Path("/mnt/f/shale-data/evals")) / f"_tmp_t2eval_{int(time.time())}"
        td_base.mkdir(parents=True, exist_ok=True)
    else:
        td_base = Path(tempfile.mkdtemp(prefix="shale_t2eval_"))
    try:
        tmp_dir = td_base
        mc_specs = [(t, t2_dir / MC_TASKS[t][idx_file]) for t in tasks if t in MC_TASKS]
        mc_results = run_mc_tasks_batched(
            args.shale, args.model, args.bpe, mc_specs,
            args.backend, args.threads, args.ctx, args.dry_run, tmp_dir,
        )
        for t in tasks:
            if t in MC_TASKS:
                results["tasks"][t] = mc_results[t]
            elif t in GEN_TASKS:
                p = t2_dir / GEN_TASKS[t][idx_file]
                results["tasks"][t] = run_gen_task(
                    args.shale, args.model, args.bpe, t, p,
                    args.backend, args.threads, args.tokens, args.ctx,
                    args.chat_fmt, args.few_shot, args.dry_run, tmp_dir,
                    think_mode=args.think_mode,
                )
            else:
                print(f"  [WARN] Unknown Tier-2 task '{t}', skipping.")
    finally:
        shutil.rmtree(td_base, ignore_errors=True)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[SAVED] {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
