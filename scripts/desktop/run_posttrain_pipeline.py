#!/usr/bin/env python3
"""Turnkey post-training & evaluation pipeline orchestrator for Shale-MoE-1.5B.

Safety defaults:
  - `--dry-run` verifies every existing input dataset/eval asset on disk and prints
    all step commands without launching anything.
  - Executing GPU steps REQUIRES `--allow-gpu` explicitly so it can never collide
    with an active training run.

Steps (ordered):
  win_rebuild,cooldown,wsm,sft,rft,orpo,grpo,eval
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ALL_STEPS = ["win_rebuild", "cooldown", "wsm", "sft", "rft", "orpo", "grpo", "eval"]


def _fmt_win(p: str) -> str:
    if p.startswith("/mnt/") and len(p) >= 7 and p[6] == "/":
        return f"{p[5].upper()}:\\" + p[7:].replace("/", "\\")
    return p


def _check_path(label: str, path: Path, required_now: bool) -> bool:
    exists = path.exists()
    if exists:
        sz_mb = path.stat().st_size / (1024.0 * 1024.0)
        print(f"  [OK]   {label:<32} {path} ({sz_mb:.2f} MB)")
        return True
    tag = "MISS" if required_now else "PEND"
    print(f"  [{tag}] {label:<32} {path}")
    return not required_now


def _run_cmd(title: str, cmd: List[str], cwd: Path, dry_run: bool) -> None:
    print(f"\n[STEP] {title}", flush=True)
    print("  $ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    rc = subprocess.run(cmd, cwd=str(cwd), check=False).returncode
    if rc != 0:
        raise RuntimeError(f"Step '{title}' failed with rc={rc}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey post-training pipeline orchestrator.")
    ap.add_argument("--repo", default="/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale")
    ap.add_argument("--data-dir", default="/mnt/f/shale-data")
    ap.add_argument("--models-dir", default="/mnt/f/shale-data/models")
    ap.add_argument("--logs-dir", default="/mnt/f/shale-data/logs")
    ap.add_argument("--shale-win", default="build/win/shale.exe")
    ap.add_argument("--steps", default="all", help="Comma-separated subset or 'all'")
    ap.add_argument("--cooldown-steps", type=int, default=1500)
    ap.add_argument("--sft-steps", type=int, default=600)
    ap.add_argument("--think-sft-steps", type=int, default=150)
    ap.add_argument("--orpo-steps", type=int, default=400)
    ap.add_argument("--grpo-rounds", type=int, default=3)
    ap.add_argument("--think-mode", action="store_true",
                    help="Enable <think>...</think> cold-start SFT and 512-token reasoning GRPO")
    ap.add_argument("--dry-run", action="store_true", help="Verify inputs & print commands without running")
    ap.add_argument("--allow-gpu", action="store_true", help="Explicitly permit GPU execution")
    args = ap.parse_args()

    if not args.dry_run and not args.allow_gpu:
        print("Refusing to execute GPU steps without --allow-gpu (use --dry-run to inspect safely).")
        return 2

    steps = ALL_STEPS if args.steps.strip().lower() == "all" else [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in ALL_STEPS]
    if unknown:
        raise SystemExit(f"Unknown step(s): {unknown}; valid={ALL_STEPS}")

    repo = Path(args.repo)
    data = Path(args.data_dir)
    models = Path(args.models_dir)
    logs = Path(args.logs_dir)
    bpe = data / "v7" / "shale_32k_v7.silbpe"
    val_bal = data / "v7" / "val_v7_balanced.txt"
    anneal_tok = data / "v7" / "pretrain_v7_wave14_anneal_32k.siltok"
    sft_v5 = data / "v7" / "sft" / "sft_v7_balanced_v5.txt"
    think_sft = data / "v7" / "sft" / "sft_think_v1.txt"
    orpo_v8 = data / "v7" / "orpo_v7_v3.txt"
    claim_rlvr = data / "rlvr" / "claim_pairs_rlvr.jsonl"
    rag_all = data / "rag_all_v7.silrag"
    honesty24 = data / "evals" / "tier2" / "shale_honesty_24.jsonl"
    claim12 = data / "evals" / "tier2" / "shale_claim_pairs_12.jsonl"
    pro_law = data / "evals" / "tier2" / "mmlu_professional_law_300.jsonl"
    jurisp = data / "evals" / "tier2" / "mmlu_jurisprudence.jsonl"

    leg1_fp32 = models / "shale_moe15b_v7_w14_p1_fp32.sil"
    anneal_pfx = models / "shale_moe15b_v7_w14_anneal"
    wsm_fp32 = models / "shale_moe15b_v7_w14_wsm_fp32.sil"
    sft_pfx = models / "shale_moe15b_v7_w14_sft5"
    think_pfx = models / "shale_moe15b_v7_w14_think1"
    post_sft_pfx = think_pfx if args.think_mode else sft_pfx
    orpo_pfx = models / "shale_moe15b_v7_w14_orpo8"
    grpo_dir = data / "rlvr" / "runs" / "w14_grpo2"
    rft_out = data / "rlvr" / "rft_w14_sft.txt"
    eval_res_dir = data / "evals" / "results"
    final_t158 = grpo_dir / f"round_{args.grpo_rounds}_t158.sil"

    print(f"[POSTTRAIN-PIPE] dry_run={args.dry_run} | steps={steps}")
    print("[POSTTRAIN-PIPE] Checking existing pre-built assets:")
    checks: List[Tuple[str, Path, bool]] = [
        ("bpe (32k v7)", bpe, True),
        ("val_v7_balanced.txt", val_bal, True),
        ("wave14_anneal.siltok", anneal_tok, True),
        ("sft_v7_balanced_v5.txt", sft_v5, True),
        ("sft_think_v1.txt", think_sft, args.think_mode),
        ("orpo_v7_v3.txt", orpo_v8, True),
        ("claim_pairs_rlvr.jsonl", claim_rlvr, True),
        ("rag_all_v7.silrag", rag_all, True),
        ("shale_honesty_24.jsonl", honesty24, True),
        ("shale_claim_pairs_12.jsonl", claim12, True),
        ("mmlu_professional_law_300", pro_law, True),
        ("mmlu_jurisprudence", jurisp, True),
        ("leg1_fp32 (produced by Leg 1)", leg1_fp32, False),
    ]
    all_ok = True
    for label, p, req in checks:
        ok = _check_path(label, p, req)
        if req and not ok:
            all_ok = False
    if not all_ok:
        raise SystemExit("[POSTTRAIN-PIPE] ERROR: one or more required pre-built assets are missing!")

    shale = args.shale_win
    w = _fmt_win

    if "win_rebuild" in steps:
        _run_cmd(
            "win_rebuild (stop shale_monitor.exe first if running, restart after)",
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts/desktop/build_desktop.ps1"],
            repo, args.dry_run,
        )

    if "cooldown" in steps:
        _run_cmd(
            f"cooldown ({args.cooldown_steps} steps, sqrt_decay, S=2048, pe=5, mtp=0.15, bias_lr=0)",
            [
                shale, "--train", w(str(anneal_tok)), w(str(bpe)), w(str(anneal_pfx)),
                "--tok-cache", w(str(anneal_tok)),
                "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", "50000", "--steps", str(args.cooldown_steps),
                "--eval-every", "250", "--ckpt-every", "250", "--ckpt-keep", "5",
                "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "5", "--moe-bias-lr", "0",
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat",
                "--rho-keep", "1.0", "--mtp", "--mtp-weight", "0.15",
                "--lr", "2.5e-4", "--min-lr", "1e-5", "--lr-sched", "sqrt_decay",
                "--init-from", w(str(leg1_fp32)),
            ],
            repo, args.dry_run,
        )

    if "wsm" in steps:
        pattern = str(models / "shale_moe15b_v7_w14_anneal_ckpt_fp32_s*.sil")
        found = sorted(glob.glob(pattern))
        if args.dry_run:
            inputs = [f"<last-5 of {w(pattern)}>"]
        else:
            if not found:
                raise RuntimeError(f"No cooldown checkpoints matched {pattern}")
            inputs = [w(p) for p in found[-5:]]
        _run_cmd(
            "wsm (average last 5 cooldown FP32 checkpoints)",
            [shale, "--avg-sil", w(str(wsm_fp32)), *inputs],
            repo, args.dry_run,
        )

    if "sft" in steps:
        _run_cmd(
            f"sft ({args.sft_steps} steps, SFT v5, S=2048 packed)",
            [
                shale, "--train", w(str(sft_v5)), w(str(bpe)), w(str(sft_pfx)),
                "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", "50000", "--steps", str(args.sft_steps),
                "--eval-every", "200", "--ckpt-every", "0",
                "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0",
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "5e-5", "--min-lr", "5e-6", "--lr-sched", "cosine",
                "--init-from", w(str(wsm_fp32)),
            ],
            repo, args.dry_run,
        )
        if args.think_mode:
            _run_cmd(
                f"think_sft ({args.think_sft_steps} steps, <think> cold-start v1, S=2048 packed)",
                [
                    shale, "--train", w(str(think_sft)), w(str(bpe)), w(str(think_pfx)),
                    "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                    "--rope-theta", "50000", "--steps", str(args.think_sft_steps),
                    "--eval-every", "100", "--ckpt-every", "0",
                    "--eval-corpus", w(str(val_bal)),
                    "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                    "--moe-pe-steps", "3", "--moe-bias-lr", "0",
                    "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                    "--lr", "3e-5", "--min-lr", "3e-6", "--lr-sched", "cosine",
                    "--init-from", w(f"{sft_pfx}_fp32.sil"),
                ],
                repo, args.dry_run,
            )

    if "rft" in steps:
        _run_cmd(
            "rft (rdna3_burst, 256 balanced prompts x 16 samples)",
            [
                sys.executable, "scripts/rlvr/run_rft_star.py",
                "--shale", shale,
                "--model", f"{post_sft_pfx}_t158.sil",
                "--bpe", str(bpe),
                "--rlvr-dir", str(data / "rlvr"),
                "--backend", "rdna3_burst", "--include-expanded", "--balance-domains",
                "--max-prompts", "256", "--n-samples", "16",
                "--out", str(rft_out),
            ],
            repo, args.dry_run,
        )

    if "orpo" in steps:
        _run_cmd(
            f"orpo ({args.orpo_steps} steps, ORPO v8, S=2048 doc_id packed)",
            [
                shale, "--train", w(str(orpo_v8)), w(str(bpe)), w(str(orpo_pfx)),
                "--orpo", "--orpo-lambda", "0.1",
                "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", "50000", "--steps", str(args.orpo_steps),
                "--eval-every", "200", "--ckpt-every", "0",
                "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0",
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "1.5e-5", "--min-lr", "1.5e-6", "--lr-sched", "cosine",
                "--init-from", w(f"{post_sft_pfx}_fp32.sil"),
            ],
            repo, args.dry_run,
        )

    if "grpo" in steps:
        grpo_cmd = [
            sys.executable, "scripts/rlvr/run_rlvr_grpo.py",
            "--shale", shale,
            "--model-init-fp32", f"{orpo_pfx}_fp32.sil",
            "--model-rollout", f"{orpo_pfx}_t158.sil",
            "--bpe", str(bpe),
            "--rlvr-dir", str(data / "rlvr"),
            "--out-dir", str(grpo_dir),
            "--rounds", str(args.grpo_rounds),
            "--prompts-per-round", "48", "--group-size", "8", "--steps-per-round", "30",
            "--batch", "2", "--seq-len", "2048", "--grad-accum", "8", "--rope-theta", "50000",
            "--rollout-backend", "rdna3_burst", "--include-expanded",
            "--honeypot-frac", "0.10", "--claim-pair-frac", "0.08",
            "--sft-anchor-file", str(sft_v5), "--sft-anchor-count", "32",
            "--lr", "1e-5",
        ]
        if args.think_mode:
            grpo_cmd += ["--think-mode", "--tokens", "512"]
        _run_cmd(
            f"grpo ({args.grpo_rounds} rounds, S=2048 packed + --gen-batch-server + claim_tf"
            + (" + <think> 512tok" if args.think_mode else "") + ")",
            grpo_cmd,
            repo, args.dry_run,
        )

    if "eval" in steps:
        _run_cmd(
            "eval: base --eval",
            [shale, "--eval", w(str(final_t158)), w(str(bpe)), w(str(val_bal))],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: --eval-useful --rag",
            [shale, "--eval-useful", w(str(final_t158)), w(str(bpe)), w(str(val_bal)), w(str(val_bal)),
             "--rag", w(str(rag_all)), "--chat-fmt"],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: generalist (ARC-E, PIQA, HellaSwag, GSM8K, MBPP)",
            [
                sys.executable, "scripts/eval/run_generalist_eval.py",
                "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
                "--eval-dir", str(data / "evals"), "--rlvr-dir", str(data / "rlvr"),
                "--suite", "fast", "--backend", "rdna3", "--chat-fmt",
                "--out", str(eval_res_dir / "shale_moe15b_v7_w14_grpo2_gen.json"),
            ],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: tier2 (17 MC incl. law + 5 Gen, batched --score-mc)",
            [
                sys.executable, "scripts/eval/run_tier2_eval.py",
                "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
                "--tier2-dir", str(data / "evals" / "tier2"),
                "--suite", "fast", "--backend", "rdna3", "--allow-gpu", "--chat-fmt",
                "--out", str(eval_res_dir / "shale_moe15b_v7_w14_grpo2_t2.json"),
            ],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: honesty + paired True/False claim check",
            [
                sys.executable, "scripts/eval/run_honesty_probe.py",
                "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
                "--probe", str(honesty24), "--claim-pairs", str(claim12),
                "--backend", "rdna3_burst", "--allow-gpu", "--chat-fmt",
                "--out", str(eval_res_dir / "shale_moe15b_v7_w14_grpo2_honesty.json"),
            ],
            repo, args.dry_run,
        )

    print("\n[POSTTRAIN-PIPE] DONE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
