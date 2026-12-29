#!/usr/bin/env python3
"""Turnkey post-training & evaluation pipeline orchestrator for Shale-MoE-1.5B.

Safety defaults:
  - `--dry-run` verifies every existing input dataset/eval asset on disk and prints
    all stage commands without launching anything.
  - Executing GPU stages REQUIRES `--allow-gpu` explicitly so it can never collide
    with an active training run.

Stages (ordered):
  win_rebuild,cooldown,wsm,sft,branch_chat,branch_think,ties_merge,hybrid_tune,eval
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ALL_STAGES = [
    "win_rebuild",
    "cooldown",
    "wsm",
    "sft",
    "branch_chat",
    "branch_think",
    "ties_merge",
    "hybrid_tune",
    "eval",
]


def _fmt_win(p: str) -> str:
    if p.startswith("/mnt/") and len(p) >= 7 and p[6] == "/":
        return f"{p[5].upper()}:\\" + p[7:].replace("/", "\\")
    return p


def _check_path(label: str, path: Path, required_now: bool) -> bool:
    if path.exists():
        sz_mb = path.stat().st_size / (1024.0 * 1024.0)
        print(f"  [OK]   {label:<34} {path} ({sz_mb:.2f} MB)")
        return True
    tag = "MISS" if required_now else "PEND"
    print(f"  [{tag}] {label:<34} {path}")
    return not required_now


def _run_cmd(title: str, cmd: List[str], cwd: Path, dry_run: bool) -> None:
    print(f"\n[STAGE] {title}", flush=True)
    print("  $ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    rc = subprocess.run(cmd, cwd=str(cwd), check=False).returncode
    if rc != 0:
        raise RuntimeError(f"Stage '{title}' failed with rc={rc}")


def _qa_gate(
    title: str,
    shale: str,
    model_t158: Path,
    bpe: Path,
    rag_open: Path,
    eval_qa_dir: Path,
    out_json: Path,
    repo: Path,
    backend: str,
    dry_run: bool,
    full_audit: bool = False,
) -> None:
    cmd = [
        sys.executable, "scripts/eval/run_qa_eval.py",
        "--shale", shale,
        "--model", str(model_t158),
        "--bpe", str(bpe),
        "--eval-dir", str(eval_qa_dir),
        "--rag", str(rag_open),
        "--backend", backend,
        "--allow-gpu",
        "--out", str(out_json),
    ]
    _run_cmd(f"qa_gate: {title}", cmd, repo, dry_run)
    if full_audit:
        audit_cmd = [
            sys.executable, "scripts/eval/audit_chat_behavior.py",
            "--shale", shale, "--model", str(model_t158), "--bpe", str(bpe),
            "--rag", str(rag_open), "--eval-dir", str(eval_qa_dir),
            "--backend", backend, "--allow-gpu",
            "--out", str(out_json).replace("_qa.json", "_audit.json"),
        ]
        _run_cmd(f"audit_gate: {title}", audit_cmd, repo, dry_run)


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey parallel-branch post-training pipeline orchestrator.")
    ap.add_argument("--repo", default="/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale")
    ap.add_argument("--data-dir", default="/mnt/f/shale-data")
    ap.add_argument("--models-dir", default="/mnt/f/shale-data/models")
    ap.add_argument("--shale-win", default="build/win/shale.exe")
    ap.add_argument("--run-tag", default="w15")
    ap.add_argument("--base-fp32", default="", help="Override base FP32 checkpoint path")
    ap.add_argument("--anneal-tok", default="pretrain_v7_wave15_anneal_32k.siltok")
    ap.add_argument("--stages", default="all", help="Comma-separated subset or 'all'")
    ap.add_argument("--cooldown-steps", type=int, default=1500)
    ap.add_argument("--sft-steps", type=int, default=650)
    ap.add_argument("--think-sft-steps", type=int, default=160)
    ap.add_argument("--orpo-steps", type=int, default=380)
    ap.add_argument("--grpo-rounds", type=int, default=3)
    ap.add_argument("--hybrid-steps", type=int, default=120)
    ap.add_argument("--ties-density", type=float, default=0.2)
    ap.add_argument("--ties-scale", type=float, default=1.0)
    ap.add_argument("--no-qa-eval-gate", action="store_true")
    ap.add_argument("--full-stage-audit", action="store_true",
                    help="Run audit_chat_behavior.py after each stage gate in addition to run_qa_eval.py")
    ap.add_argument("--eval-backend", default="rdna3")
    ap.add_argument("--dry-run", action="store_true", help="Verify inputs & print commands without running")
    ap.add_argument("--allow-gpu", action="store_true", help="Explicitly permit GPU execution")
    args = ap.parse_args()

    if not args.dry_run and not args.allow_gpu:
        print("Refusing to execute GPU stages without --allow-gpu (use --dry-run to inspect safely).")
        return 2

    stages = ALL_STAGES if args.stages.strip().lower() == "all" else [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise SystemExit(f"Unknown stage(s): {unknown}; valid={ALL_STAGES}")

    tag = args.run_tag
    repo = Path(args.repo)
    data = Path(args.data_dir)
    models = Path(args.models_dir)
    bpe = data / "v7" / "shale_32k_v7.silbpe"
    val_bal = data / "v7" / "val_v7_balanced.txt"
    anneal_tok = Path(args.anneal_tok)
    if not anneal_tok.is_absolute():
        anneal_tok = data / "v7" / anneal_tok
    sft_v8 = data / "v7" / "sft" / "sft_v7_balanced_v8.jsonl"
    orpo_v6 = data / "v7" / "orpo_v7_v6.jsonl"
    think_v2 = data / "v7" / "sft" / "sft_think_v2.txt"
    hybrid_v3 = data / "v7" / "sft" / "sft_hybrid_think_v3.jsonl"
    abstain_rlvr = data / "rlvr" / "rag_abstain_rlvr.jsonl"
    claim_rlvr = data / "rlvr" / "claim_pairs_rlvr.jsonl"
    rag_open = data / "rag_open_v7.silrag"
    eval_qa_dir = data / "evals" / "qa"
    honesty24 = data / "evals" / "tier2" / "shale_honesty_24.jsonl"
    claim12 = data / "evals" / "tier2" / "shale_claim_pairs_12.jsonl"
    eval_res_dir = data / "evals" / "results"

    base_fp32 = Path(args.base_fp32) if args.base_fp32 else (models / f"shale_moe15b_v7_{tag}_p1_fp32.sil")
    anneal_pfx = models / f"shale_moe15b_v7_{tag}_anneal"
    wsm_fp32 = models / f"shale_moe15b_v7_{tag}_wsm_fp32.sil"
    sft_pfx = models / f"shale_moe15b_v7_{tag}_sft"
    sft_fp32 = Path(f"{sft_pfx}_fp32.sil")
    sft_t158 = Path(f"{sft_pfx}_t158.sil")
    chat_pfx = models / f"shale_moe15b_v7_{tag}_branch_chat"
    chat_fp32 = Path(f"{chat_pfx}_fp32.sil")
    chat_t158 = Path(f"{chat_pfx}_t158.sil")
    think_sft_pfx = models / f"shale_moe15b_v7_{tag}_think_sft"
    grpo_dir = data / "rlvr" / "runs" / f"{tag}_branch_think"
    think_fp32 = grpo_dir / f"round_{args.grpo_rounds}_fp32.sil"
    think_t158 = grpo_dir / f"round_{args.grpo_rounds}_t158.sil"
    merged_fp32 = models / f"shale_moe15b_v7_{tag}_merged_fp32.sil"
    merged_t158 = models / f"shale_moe15b_v7_{tag}_merged_t158.sil"
    hybrid_pfx = models / f"shale_moe15b_v7_{tag}_hybrid"
    final_t158 = Path(f"{hybrid_pfx}_t158.sil")

    print(f"[POSTTRAIN-PIPE] dry_run={args.dry_run} | tag={tag} | stages={stages}")
    print("[POSTTRAIN-PIPE] Checking assets:")
    checks: List[Tuple[str, Path, bool]] = [
        ("bpe (32k v7)", bpe, True),
        ("val_v7_balanced.txt", val_bal, True),
        ("anneal_tok", anneal_tok, True),
        ("sft_v7_balanced_v8.jsonl", sft_v8, True),
        ("orpo_v7_v6.jsonl", orpo_v6, True),
        ("sft_think_v2.txt", think_v2, True),
        ("sft_hybrid_think_v3.jsonl", hybrid_v3, True),
        ("rag_abstain_rlvr.jsonl", abstain_rlvr, True),
        ("claim_pairs_rlvr.jsonl", claim_rlvr, True),
        ("rag_open_v7.silrag", rag_open, True),
        ("evals/qa/manifest_qa.json", eval_qa_dir / "manifest_qa.json", True),
        ("shale_honesty_24.jsonl", honesty24, True),
        ("shale_claim_pairs_12.jsonl", claim12, True),
        ("base_fp32 (produced by Leg 1)", base_fp32, False),
    ]
    all_ok = True
    for label, p, req in checks:
        if not _check_path(label, p, req) and req:
            all_ok = False
    if not all_ok:
        raise SystemExit("[POSTTRAIN-PIPE] ERROR: one or more required pre-built assets are missing!")

    shale = args.shale_win
    w = _fmt_win
    qa_gate = not args.no_qa_eval_gate
    full_audit = args.full_stage_audit

    if "win_rebuild" in stages:
        _run_cmd(
            "win_rebuild (stop shale_monitor.exe first if running, restart after)",
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts/desktop/build_desktop.ps1"],
            repo, args.dry_run,
        )

    if "cooldown" in stages:
        _run_cmd(
            f"cooldown ({args.cooldown_steps} steps, sqrt_decay, S=2048)",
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
                "--init-from", w(str(base_fp32)),
            ],
            repo, args.dry_run,
        )

    if "wsm" in stages:
        pattern = str(models / f"shale_moe15b_v7_{tag}_anneal_ckpt_fp32_s*.sil")
        found = sorted(glob.glob(pattern))
        inputs = [f"<last-5 of {w(pattern)}>"] if args.dry_run else [w(p) for p in found[-5:]]
        if not args.dry_run and not inputs:
            raise RuntimeError(f"No cooldown checkpoints matched {pattern}")
        _run_cmd("wsm (average last 5 cooldown FP32 checkpoints)", [shale, "--avg-sil", w(str(wsm_fp32)), *inputs], repo, args.dry_run)

    if "sft" in stages:
        _run_cmd(
            f"sft anchor ({args.sft_steps} steps, sft_v7_balanced_v8.jsonl, S=2048)",
            [
                shale, "--train", w(str(sft_v8)), w(str(bpe)), w(str(sft_pfx)),
                "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", "50000", "--steps", str(args.sft_steps),
                "--eval-every", "200", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0",
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "5e-5", "--min-lr", "5e-6", "--lr-sched", "cosine",
                "--init-from", w(str(wsm_fp32)),
            ],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("sft", shale, sft_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_sft_qa.json", repo, args.eval_backend, args.dry_run, full_audit)

    if "branch_chat" in stages:
        _run_cmd(
            f"branch_chat ORPO ({args.orpo_steps} steps, orpo_v7_v6.jsonl, off SFT anchor)",
            [
                shale, "--train", w(str(orpo_v6)), w(str(bpe)), w(str(chat_pfx)),
                "--orpo", "--orpo-lambda", "0.1",
                "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", "50000", "--steps", str(args.orpo_steps),
                "--eval-every", "200", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0",
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "1.5e-5", "--min-lr", "1.5e-6", "--lr-sched", "cosine",
                "--init-from", w(str(sft_fp32)),
            ],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("branch_chat", shale, chat_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_branch_chat_qa.json", repo, args.eval_backend, args.dry_run, full_audit)

    if "branch_think" in stages:
        _run_cmd(
            f"branch_think cold-start SFT ({args.think_sft_steps} steps, sft_think_v2.txt, off SFT anchor)",
            [
                shale, "--train", w(str(think_v2)), w(str(bpe)), w(str(think_sft_pfx)),
                "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", "50000", "--steps", str(args.think_sft_steps),
                "--eval-every", "100", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0",
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "3e-5", "--min-lr", "3e-6", "--lr-sched", "cosine",
                "--init-from", w(str(sft_fp32)),
            ],
            repo, args.dry_run,
        )
        _run_cmd(
            f"branch_think CREMA RLVR ({args.grpo_rounds} rounds, Abstain-R1 + edit_repair + <think>)",
            [
                sys.executable, "scripts/rlvr/run_rlvr_grpo.py",
                "--shale", shale,
                "--model-init-fp32", f"{think_sft_pfx}_fp32.sil",
                "--model-rollout", f"{think_sft_pfx}_t158.sil",
                "--bpe", str(bpe),
                "--rlvr-dir", str(data / "rlvr"),
                "--out-dir", str(grpo_dir),
                "--rounds", str(args.grpo_rounds),
                "--prompts-per-round", "48", "--group-size", "8", "--steps-per-round", "30",
                "--batch", "2", "--seq-len", "2048", "--grad-accum", "8", "--rope-theta", "50000",
                "--rollout-backend", "rdna3_burst", "--include-expanded",
                "--rag-frac", "0.20", "--edit-repair-frac", "0.10",
                "--honeypot-frac", "0.08", "--claim-pair-frac", "0.08",
                "--sft-anchor-file", str(sft_v8), "--sft-anchor-count", "32",
                "--think-mode", "--tokens", "512", "--crema", "--lr", "1e-5",
            ],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("branch_think", shale, think_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_branch_think_qa.json", repo, args.eval_backend, args.dry_run, full_audit)

    if "ties_merge" in stages:
        _run_cmd(
            f"ties_merge (density={args.ties_density}, scale={args.ties_scale})",
            [
                shale, "--ties-merge", w(str(merged_fp32)), w(str(sft_fp32)),
                w(str(chat_fp32)), w(str(think_fp32)),
                "--density", str(args.ties_density), "--scale", str(args.ties_scale),
            ],
            repo, args.dry_run,
        )
        _run_cmd(
            "ties_merge quantize (t158, fp16-head)",
            [shale, "--quantize", w(str(merged_fp32)), w(str(merged_t158)), "t158", "--fp16-head"],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("ties_merge", shale, merged_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_merged_qa.json", repo, args.eval_backend, args.dry_run, full_audit)

    if "hybrid_tune" in stages:
        _run_cmd(
            f"hybrid_tune ({args.hybrid_steps} steps, sft_hybrid_think_v3.jsonl, post-merge)",
            [
                shale, "--train", w(str(hybrid_v3)), w(str(bpe)), w(str(hybrid_pfx)),
                "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", "50000", "--steps", str(args.hybrid_steps),
                "--eval-every", "60", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0",
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "1.5e-5", "--min-lr", "1.5e-6", "--lr-sched", "cosine",
                "--init-from", w(str(merged_fp32)),
            ],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("hybrid_tune", shale, final_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_hybrid_qa.json", repo, args.eval_backend, args.dry_run, full_audit)

    if "eval" in stages:
        _run_cmd("eval: base --eval", [shale, "--eval", w(str(final_t158)), w(str(bpe)), w(str(val_bal))], repo, args.dry_run)
        _run_cmd(
            "eval: --eval-useful --rag",
            [shale, "--eval-useful", w(str(final_t158)), w(str(bpe)), w(str(val_bal)), w(str(val_bal)), "--rag", w(str(rag_open)), "--chat-fmt"],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: qa (no-RAG)",
            [sys.executable, "scripts/eval/run_qa_eval.py", "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
             "--eval-dir", str(eval_qa_dir), "--backend", args.eval_backend, "--allow-gpu",
             "--out", str(eval_res_dir / f"{tag}_final_qa_norag.json")],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: qa (with rag_open_v7.silrag)",
            [sys.executable, "scripts/eval/run_qa_eval.py", "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
             "--eval-dir", str(eval_qa_dir), "--rag", str(rag_open), "--backend", args.eval_backend, "--allow-gpu",
             "--out", str(eval_res_dir / f"{tag}_final_qa_rag.json")],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: generalist",
            [sys.executable, "scripts/eval/run_generalist_eval.py", "--shale", shale, "--model", str(final_t158),
             "--bpe", str(bpe), "--eval-dir", str(data / "evals"), "--rlvr-dir", str(data / "rlvr"),
             "--suite", "fast", "--backend", args.eval_backend, "--chat-fmt",
             "--out", str(eval_res_dir / f"{tag}_final_gen.json")],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: tier2",
            [sys.executable, "scripts/eval/run_tier2_eval.py", "--shale", shale, "--model", str(final_t158),
             "--bpe", str(bpe), "--tier2-dir", str(data / "evals" / "tier2"), "--suite", "fast",
             "--backend", args.eval_backend, "--allow-gpu", "--chat-fmt",
             "--out", str(eval_res_dir / f"{tag}_final_t2.json")],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: honesty + claim pairs",
            [sys.executable, "scripts/eval/run_honesty_probe.py", "--shale", shale, "--model", str(final_t158),
             "--bpe", str(bpe), "--probe", str(honesty24), "--claim-pairs", str(claim12),
             "--backend", "rdna3_burst", "--allow-gpu", "--chat-fmt",
             "--out", str(eval_res_dir / f"{tag}_final_honesty.json")],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: behavior audit vs Wave 14 baseline",
            [sys.executable, "scripts/eval/audit_chat_behavior.py", "--shale", shale, "--model", str(final_t158),
             "--bpe", str(bpe), "--rag", str(rag_open), "--eval-dir", str(eval_qa_dir),
             "--backend", args.eval_backend, "--allow-gpu",
             "--out", str(eval_res_dir / f"{tag}_final_audit_behavior.json")],
            repo, args.dry_run,
        )
        _run_cmd(
            "eval: 100-conv fuzz vs Wave 14 baseline",
            [sys.executable, "scripts/eval/fuzz_conversations.py", "--spawn-server",
             "--shale", shale, "--model", str(final_t158),
             "--bpe", str(bpe), "--rag", str(rag_open), "--eval-dir", str(eval_qa_dir),
             "--backend", args.eval_backend, "--allow-gpu",
             "--out", str(eval_res_dir / f"{tag}_final_fuzz.json")],
            repo, args.dry_run,
        )

    print("\n[POSTTRAIN-PIPE] DONE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
