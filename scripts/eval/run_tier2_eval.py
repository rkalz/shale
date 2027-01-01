#!/usr/bin/env python3
"""Tier-2 evaluation runner for Shale (CPU-safe by default; zero GPU unless --allow-gpu).

Tasks:
  MC:  arc_challenge, mmlu, astronomy, prehistory, electrical_engineering, college_cs,
       computer_security, abstract_algebra, college_mathematics, formal_logic,
       philosophy, moral_disputes, moral_scenarios, logical_fallacies, world_religions
  Gen: ifeval, humaneval_plus, mbpp_plus, math500, niah2048, niah4096, niah8192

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
from typing import Any, Dict, List, Optional, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
_RLVR_DIR = str(Path(__file__).resolve().parent.parent / "rlvr")
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if _RLVR_DIR not in sys.path:
    sys.path.insert(0, _RLVR_DIR)

import verifiers as V  # noqa: E402
import tier2_verifiers as T2  # noqa: E402
from _eval_lib.mc_runner import (  # noqa: E402, F401
    _clean_tsv_field,
    _to_bin_path,
    load_jsonl,
    run_mc_task as _run_mc_task_impl,
    run_mc_tasks_batched as _run_mc_tasks_batched_impl,
)
from _eval_lib.serve_client import ShaleServeClient  # noqa: E402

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
    "niah4096": ("niah_4096.jsonl", "niah_4096.jsonl"),
    "niah8192": ("niah_8192.jsonl", "niah_8192.jsonl"),
}
GPU_BACKENDS = {"rdna3", "rdna3_burst", "vulkan", "d3d12", "gpu", "gt740m", "mega", "hd4000", "hd4000_mega"}


def format_gen_prompt(task: str, row: Dict[str, Any], chat_fmt: bool, few_shot: bool, think_mode: bool = False) -> str:
    if task == "ifeval":
        return row["prompt"]
    if task in ("niah2048", "niah4096", "niah8192"):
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
    _ = think_mode
    return _run_mc_task_impl(
        shale, model, bpe, task, data_path, backend, threads, ctx, tmp_dir,
        dry_run=dry_run, clean_tsv=True, log_style="tier2",
    )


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
    kv: str = "",
    max_items: int = 0,
) -> Dict[str, Dict[str, Any]]:
    return _run_mc_tasks_batched_impl(
        shale, model, bpe, task_specs, backend, threads, ctx, tmp_dir,
        dry_run=dry_run, clean_tsv=True, log_style="tier2", kv=kv, max_items=max_items,
    )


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

    if task in ("niah2048", "niah4096", "niah8192"):
        ok = 0
        preds = []
        for it in items_out:
            src = by_id[it["id"]]
            rew, ext, passed = T2.verify_niah_passkey(it["completion"], src["passkey"])
            if passed:
                ok += 1
            preds.append({"id": it["id"], "passed": passed, "gold": src["passkey"], "extracted": ext, "target_tokens": src["target_tokens"], "depth": src["depth"], "n_gen": it["n_gen"]})
        return ok, preds, extra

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
    client: Optional[ShaleServeClient] = None,
    max_items: int = 0,
) -> Dict[str, Any]:
    rows = load_jsonl(data_path)
    if max_items > 0:
        rows = rows[:max_items]
    by_id = {str(r["id"]): r for r in rows}
    stops: List[str] = []
    if task == "math500" and not chat_fmt:
        stops = ["\\nProblem:"]
    elif task == "mbpp_plus" and not chat_fmt:
        stops = ["\\n# Task:", "\\n```"]
    elif task in ("niah2048", "niah4096", "niah8192"):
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
        sample_rows = rows[: min(10, len(rows))]
        synth: List[Dict[str, Any]] = []
        think_prefix = "<think>Step by step reasoning.</think>\n" if think_mode and task in ("math500", "humaneval_plus", "mbpp_plus") else ""
        for r in sample_rows:
            if task == "math500":
                comp = f"{think_prefix}Final answer: \\boxed{{{r['answer']}}}"
            elif task in ("niah2048", "niah4096", "niah8192"):
                comp = f" {r['passkey']}."
            elif task in ("humaneval_plus", "mbpp_plus"):
                comp = f"{think_prefix}{r.get('canonical_solution', '')}"
            else:
                comp = "dry run response"
            synth.append({"id": str(r["id"]), "n_gen": 1, "completion": comp})
        ok_s, preds_s, _ = _grade_gen_items(task, synth, by_id, think_mode=think_mode)
        if task in ("math500", "niah2048", "niah4096", "humaneval_plus", "mbpp_plus"):
            assert ok_s == len(sample_rows), f"{task} gold self-grade failed: {ok_s}/{len(sample_rows)} {preds_s}"
        print(f"  [{task}] DRY-RUN PASS | N={len(rows)} TSV OK | sample_gold_check={ok_s}/{len(sample_rows)}")
        return {"task": task, "type": "gen", "dry_run": True, "n": len(rows), "sample_gold_ok": ok_s, "sample_gold_n": len(sample_rows), "acc": 0.0, "ok": 0, "elapsed_sec": 0.0}

    gen_ctx = max(ctx, 8192) if task == "niah8192" else (max(ctx, 4096) if task == "niah4096" else (max(ctx, 2048) if task == "niah2048" else ctx))
    gen_tok = min(tokens, 32) if task in ("niah2048", "niah4096", "niah8192") else tokens
    items_out: List[Dict[str, Any]] = []
    if client is not None and chat_fmt:
        raw_stops = [s.replace("\\n", "\n") for s in stops]
        t0 = time.time()
        for r in rows:
            prompt = _clean_tsv_field(format_gen_prompt(task, r, chat_fmt, few_shot, think_mode=think_mode))
            comp, _rag, n_gen = client.chat_complete_ex(
                [{"role": "user", "content": prompt}],
                max_tokens=gen_tok, temperature=0.0, no_repeat_ngram=0,
                stop=raw_stops or None,
            )
            items_out.append({"id": str(r["id"]), "n_gen": n_gen, "completion": comp})
        dt = time.time() - t0
    else:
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

        for line in out_tsv.read_text(encoding="utf-8", errors="replace").splitlines():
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
    ap.add_argument("--gen-backend", default="", help="Override backend for generation tasks (defaults to rdna3_burst when --backend rdna3)")
    ap.add_argument("--kv", default="", help="KV cache precision for --score-mc / --serve (fp32|fp16|int8)")
    ap.add_argument("--spawn-server", action="store_true", help="Keep one resident shale --serve open for chat-fmt generation tasks")
    ap.add_argument("--server-url", default="", help="Reuse an already-running shale --serve URL for chat-fmt generation tasks")
    ap.add_argument("--port", type=int, default=8151)
    ap.add_argument("--max-items", type=int, default=0, help="Limit rows per task (for fast smoke tests)")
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

    gen_backend = args.gen_backend or ("rdna3_burst" if args.backend.lower() == "rdna3" else args.backend)
    if not args.dry_run:
        if not (args.shale and args.model and args.bpe):
            ap.error("--shale, --model, and --bpe are required unless --dry-run is set")
        if not args.allow_gpu and (args.backend.lower() in GPU_BACKENDS or gen_backend.lower() in GPU_BACKENDS):
            raise SystemExit(f"Refusing GPU backend '{args.backend}/{gen_backend}' without --allow-gpu (use --backend avx2_vnni while GPU trains)")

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
            kv=args.kv, max_items=args.max_items,
        )
        for t in tasks:
            if t in MC_TASKS:
                results["tasks"][t] = mc_results[t]
        gen_tasks = [t for t in tasks if t in GEN_TASKS]
        use_srv = bool((args.spawn_server or args.server_url) and args.chat_fmt and not args.dry_run and gen_tasks)
        if use_srv:
            srv_ctx = max(args.ctx, 8192) if "niah8192" in gen_tasks else (max(args.ctx, 4096) if "niah4096" in gen_tasks else (max(args.ctx, 2048) if "niah2048" in gen_tasks else args.ctx))
            with ShaleServeClient(
                server_url=args.server_url, spawn_server=args.spawn_server,
                shale=args.shale, model=args.model, bpe=args.bpe,
                backend=gen_backend, threads=args.threads, kv=args.kv or "fp16",
                ctx=srv_ctx, port=args.port,
                to_bin_path=lambda p, w: _to_bin_path(Path(p), w),
            ) as cli:
                for t in gen_tasks:
                    p = t2_dir / GEN_TASKS[t][idx_file]
                    results["tasks"][t] = run_gen_task(
                        args.shale, args.model, args.bpe, t, p,
                        gen_backend, args.threads, args.tokens, args.ctx,
                        args.chat_fmt, args.few_shot, args.dry_run, tmp_dir,
                        think_mode=args.think_mode, client=cli, max_items=args.max_items,
                    )
        else:
            for t in gen_tasks:
                p = t2_dir / GEN_TASKS[t][idx_file]
                results["tasks"][t] = run_gen_task(
                    args.shale, args.model, args.bpe, t, p,
                    gen_backend, args.threads, args.tokens, args.ctx,
                    args.chat_fmt, args.few_shot, args.dry_run, tmp_dir,
                    think_mode=args.think_mode, max_items=args.max_items,
                )
        for t in tasks:
            if t not in MC_TASKS and t not in GEN_TASKS:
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
