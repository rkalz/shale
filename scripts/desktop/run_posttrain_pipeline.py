#!/usr/bin/env python3
"""Turnkey post-training & evaluation pipeline orchestrator for Shale-MoE-1.5B.

Safety defaults:
  - `--dry-run` verifies every existing input dataset/eval asset on disk and prints
    all stage commands without launching anything.
  - Executing GPU stages REQUIRES `--allow-gpu` explicitly so it can never collide
    with an active training run.

Stages (ordered):
  win_rebuild,cooldown,wsm,sft,branch_chat,branch_think,ties_merge,hybrid_tune,eval
Shorthand:
  `--stages posttrain` -> sft,branch_chat,branch_think,ties_merge,hybrid_tune,eval
"""

from __future__ import annotations

import argparse
import glob
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.pipeline_helpers import (  # noqa: E402
    build_branch_think_grpo_cmd,
    parse_weight_grid,
    run_posttrain_extra_gates,
    run_ties_merge_sweep,
    select_best_candidate,
)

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
POSTTRAIN_STAGES = ["sft", "branch_chat", "branch_think", "ties_merge", "hybrid_tune", "eval"]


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
    title: str, shale: str, model_t158: Path, bpe: Path, rag_open: Path,
    eval_qa_dir: Path, out_json: Path, repo: Path, backend: str, kv: str,
    dry_run: bool, full_audit: bool = False, *,
    spawn_server: bool = False, think_eval: bool = False,
    fast_qa_gate: int = 0, rag_embed: str = "",
) -> None:
    cmd = [
        sys.executable, "scripts/eval/run_qa_eval.py", "--shale", shale,
        "--model", str(model_t158), "--bpe", str(bpe), "--eval-dir", str(eval_qa_dir),
        "--rag", str(rag_open), "--backend", backend, "--kv", kv,
        "--allow-gpu", "--out", str(out_json),
    ]
    if rag_embed:
        cmd += ["--rag-embed", rag_embed]
    if fast_qa_gate > 0:
        cmd += ["--max-items", str(fast_qa_gate), "--max-convs", str(max(10, fast_qa_gate // 5))]
    if spawn_server:
        cmd.append("--spawn-server")
    if think_eval:
        cmd.append("--think-eval")
    _run_cmd(f"qa_gate: {title}", cmd, repo, dry_run)
    if full_audit:
        aud_name = out_json.name.replace("_qa_rag.json", "_audit.json").replace("_qa.json", "_audit.json")
        if aud_name == out_json.name:
            aud_name = f"{out_json.stem}_audit.json"
        audit_cmd = [
            sys.executable, "scripts/eval/audit_chat_behavior.py",
            "--shale", shale, "--model", str(model_t158), "--bpe", str(bpe),
            "--rag", str(rag_open), "--rag-k", "3", "--eval-dir", str(eval_qa_dir),
            "--backend", backend, "--kv", kv, "--allow-gpu",
            "--out", str(out_json.with_name(aud_name)),
        ]
        if rag_embed:
            audit_cmd += ["--rag-embed", rag_embed]
        if spawn_server:
            audit_cmd.append("--spawn-server")
        if think_eval:
            audit_cmd.append("--think-eval")
        _run_cmd(f"audit_gate: {title}", audit_cmd, repo, dry_run)


def _expand_stages(raw: str) -> List[str]:
    key = raw.strip().lower()
    if key == "all": return list(ALL_STAGES)
    out: List[str] = []
    for s in (x.strip() for x in raw.split(",") if x.strip()):
        for item in (POSTTRAIN_STAGES if s == "posttrain" else [s]):
            if item not in ALL_STAGES:
                raise SystemExit(f"Unknown stage(s): {[item]}; valid={ALL_STAGES + ['posttrain']}")
            if item not in out: out.append(item)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Turnkey parallel-branch post-training pipeline orchestrator.")
    ap.add_argument("--repo", default="/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale")
    ap.add_argument("--data-dir", default="/mnt/f/shale-data")
    ap.add_argument("--models-dir", default="/mnt/f/shale-data/models")
    ap.add_argument("--shale-win", default="build/win/shale.exe")
    ap.add_argument("--run-tag", default="w18")
    ap.add_argument("--base-fp32", default="", help="Override base FP32 checkpoint path")
    ap.add_argument("--wsm-fp32", default="", help="Override WSM FP32 anchor checkpoint path")
    ap.add_argument("--anneal-tok", default="pretrain_v7_wave18_anneal_32k.siltok")
    ap.add_argument("--sft-file", default="sft/sft_v7_balanced_v12.jsonl")
    ap.add_argument("--orpo-file", default="orpo_v7_v9.jsonl")
    ap.add_argument("--think-sft-file", default="sft/sft_think_v6.jsonl")
    ap.add_argument("--hybrid-file", default="sft/sft_hybrid_think_v5.jsonl")
    ap.add_argument("--rag-rlvr-file", default="rag_abstain_rlvr_v2.jsonl")
    ap.add_argument("--rag-file", default="rag_open_v7_hybrid_v2.silrag")
    ap.add_argument("--rag-embed", default="/mnt/f/shale-data/embedder/shale_emb_v2_6l384.silemb")
    ap.add_argument("--hint-faith-file", default="hint_faith_rlvr.jsonl")
    ap.add_argument("--hint-faith-frac", type=float, default=0.06)
    ap.add_argument("--ood-val-file", default="val_v7_ood.txt")
    ap.add_argument("--stages", default="posttrain", help="Comma-separated subset, 'posttrain', or 'all'")
    ap.add_argument("--cooldown-steps", type=int, default=2250)
    ap.add_argument("--cooldown-seq-len", type=int, default=8192)
    ap.add_argument("--cooldown-batch", type=int, default=0, help="0 = auto (1 for S>=4096, 2 otherwise)")
    ap.add_argument("--cooldown-rope-theta", type=float, default=300000.0)
    ap.add_argument("--posttrain-rope-theta", type=float, default=0.0, help="0 = inherit --cooldown-rope-theta")
    ap.add_argument("--sft-steps", type=int, default=500)
    ap.add_argument("--sft-lr", default="3e-5")
    ap.add_argument("--think-sft-steps", type=int, default=160)
    ap.add_argument("--orpo-steps", type=int, default=380)
    ap.add_argument("--grpo-rounds", type=int, default=12)
    ap.add_argument("--grpo-steps-per-round", type=int, default=15)
    ap.add_argument("--crema-beta", type=float, default=0.14)
    ap.add_argument("--hybrid-steps", type=int, default=50)
    ap.add_argument("--hybrid-lr", default="5e-6")
    ap.add_argument("--ties-density", type=float, default=0.2)
    ap.add_argument("--ties-scale", type=float, default=1.0)
    ap.add_argument("--ties-sweep", default="0.7,0.3;0.5,0.5;0.3,0.7",
                    help="Semicolon-separated w_chat,w_think pairs to sweep during ties_merge")
    ap.add_argument("--no-freeze-router", action="store_true")
    ap.add_argument("--no-promote-best", action="store_true",
                    help="Always run final eval on hybrid instead of auto-comparing merged vs hybrid")
    ap.add_argument("--no-spawn-server", action="store_true")
    ap.add_argument("--no-qa-eval-gate", action="store_true")
    ap.add_argument("--no-think-say-gate", action="store_true")
    ap.add_argument("--fs-opsd", action="store_true",
                    help="Enable FS-OPSD (arXiv:2612.42611) entropy-gated token advantages in branch_think RLVR")
    ap.add_argument("--full-stage-audit", action="store_true",
                    help="Run audit_chat_behavior.py after each stage gate in addition to run_qa_eval.py")
    ap.add_argument("--eval-backend", default="rdna3_burst")
    ap.add_argument("--eval-kv", default="fp16")
    ap.add_argument("--fast-qa-gate", type=int, default=50, help="Stratified max-items for intermediate QA gates (0=full)")
    ap.add_argument("--dry-run", action="store_true", help="Verify inputs & print commands without running")
    ap.add_argument("--allow-gpu", action="store_true", help="Explicitly permit GPU execution")
    args = ap.parse_args()

    if not args.dry_run and not args.allow_gpu:
        print("Refusing to execute GPU stages without --allow-gpu (use --dry-run to inspect safely).")
        return 2

    stages = _expand_stages(args.stages)
    tag = args.run_tag
    repo = Path(args.repo)
    data = Path(args.data_dir)
    models = Path(args.models_dir)
    bpe = data / "v7" / "shale_32k_v7.silbpe"
    val_bal = data / "v7" / "val_v7_balanced.txt"
    val_ood = data / "v7" / args.ood_val_file
    anneal_tok = Path(args.anneal_tok)
    if not anneal_tok.is_absolute():
        anneal_tok = data / "v7" / anneal_tok
    sft_data = data / "v7" / args.sft_file
    orpo_data = data / "v7" / args.orpo_file
    think_data = data / "v7" / args.think_sft_file
    hybrid_data = data / "v7" / args.hybrid_file
    abstain_rlvr = data / "rlvr" / args.rag_rlvr_file
    hint_faith_rlvr = data / "rlvr" / args.hint_faith_file
    claim_rlvr = data / "rlvr" / "claim_pairs_rlvr.jsonl"
    rag_open = Path(args.rag_file) if Path(args.rag_file).is_absolute() else (data / args.rag_file)
    eval_qa_dir = data / "evals" / "qa"
    honesty24 = data / "evals" / "tier2" / "shale_honesty_24.jsonl"
    claim12 = data / "evals" / "tier2" / "shale_claim_pairs_12.jsonl"
    eval_res_dir = data / "evals" / "results"

    def_base = models / f"shale_moe15b_v7_{tag}_{'8k' if args.cooldown_seq_len >= 8192 else 'p2'}_fp32.sil"
    base_fp32 = Path(args.base_fp32) if args.base_fp32 else def_base
    anneal_pfx = models / f"shale_moe15b_v7_{tag}_anneal"
    wsm_fp32 = Path(args.wsm_fp32) if args.wsm_fp32 else (models / f"shale_moe15b_v7_{tag}_wsm_fp32.sil")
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
    hybrid_t158 = Path(f"{hybrid_pfx}_t158.sil")

    need_cd = "cooldown" in stages
    print(f"[POSTTRAIN-PIPE] dry_run={args.dry_run} | tag={tag} | stages={stages} | freeze_router={not args.no_freeze_router}")
    print("[POSTTRAIN-PIPE] Checking assets:")
    checks: List[Tuple[str, Path, bool]] = [
        ("bpe (32k v7)", bpe, True),
        ("val_v7_balanced.txt", val_bal, True),
        (args.ood_val_file, val_ood, True),
        ("anneal_tok", anneal_tok, need_cd),
        (args.sft_file, sft_data, True),
        (args.orpo_file, orpo_data, True),
        (args.think_sft_file, think_data, True),
        (args.hybrid_file, hybrid_data, True),
        (args.rag_rlvr_file, abstain_rlvr, True),
        (args.hint_faith_file, hint_faith_rlvr, True),
        ("claim_pairs_rlvr.jsonl", claim_rlvr, True),
        (args.rag_file, rag_open, True),
        ("evals/qa/manifest_qa.json", eval_qa_dir / "manifest_qa.json", True),
        ("shale_honesty_24.jsonl", honesty24, True),
        ("shale_claim_pairs_12.jsonl", claim12, True),
        ("arc_easy_test_250.jsonl", data / "evals" / "arc_easy_test_250.jsonl", False),
        ("base_fp32 (from pretraining)", base_fp32, False),
        ("wsm_fp32 (from cooldown/wsm)", wsm_fp32, False),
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
    use_srv = not args.no_spawn_server
    fr_flag = [] if args.no_freeze_router else ["--freeze-router"]
    pt_theta = f"{(args.posttrain_rope_theta if args.posttrain_rope_theta > 0 else args.cooldown_rope_theta):g}"

    if "win_rebuild" in stages:
        _run_cmd(
            "win_rebuild (stop shale_monitor.exe first if running, restart after)",
            ["powershell", "-ExecutionPolicy", "Bypass", "-File", "scripts/desktop/build_desktop.ps1"],
            repo, args.dry_run,
        )

    if "cooldown" in stages:
        cd_batch = args.cooldown_batch if args.cooldown_batch > 0 else (1 if args.cooldown_seq_len >= 4096 else 2)
        cd_ga, cd_sac = ("8", "0") if args.cooldown_seq_len >= 8192 else ("16", "2")
        _run_cmd(
            f"cooldown ({args.cooldown_steps} steps, sqrt_decay, B={cd_batch}, S={args.cooldown_seq_len})",
            [
                shale, "--train", w(str(anneal_tok)), w(str(bpe)), w(str(anneal_pfx)),
                "--tok-cache", w(str(anneal_tok)),
                "--size", "moe1.5b", "--batch", str(cd_batch), "--seq-len", str(args.cooldown_seq_len), "--max-seq", str(args.cooldown_seq_len), "--grad-accum", cd_ga,
                "--rope-theta", f"{args.cooldown_rope_theta:g}", "--steps", str(args.cooldown_steps),
                "--eval-every", "250", "--ckpt-every", "250", "--ckpt-keep", "5",
                "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", cd_sac, "--opt", "normuon",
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
            f"sft anchor ({args.sft_steps} steps, {args.sft_file}, S=2048)",
            [
                shale, "--train", w(str(sft_data)), w(str(bpe)), w(str(sft_pfx)),
                "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", pt_theta, "--steps", str(args.sft_steps),
                "--eval-every", "200", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0", *fr_flag,
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", str(args.sft_lr), "--min-lr", "5e-6", "--lr-sched", "cosine",
                "--init-from", w(str(wsm_fp32)),
            ],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("sft", shale, sft_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_sft_qa.json",
                     repo, args.eval_backend, args.eval_kv, args.dry_run, full_audit, spawn_server=use_srv, fast_qa_gate=args.fast_qa_gate, rag_embed=args.rag_embed)

    if "branch_chat" in stages:
        _run_cmd(
            f"branch_chat ORPO ({args.orpo_steps} steps, {args.orpo_file}, off SFT anchor)",
            [
                shale, "--train", w(str(orpo_data)), w(str(bpe)), w(str(chat_pfx)),
                "--orpo", "--orpo-lambda", "0.1",
                "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", pt_theta, "--steps", str(args.orpo_steps),
                "--eval-every", "200", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0", *fr_flag,
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "1.5e-5", "--min-lr", "1.5e-6", "--lr-sched", "cosine",
                "--init-from", w(str(sft_fp32)),
            ],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("branch_chat", shale, chat_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_branch_chat_qa.json",
                     repo, args.eval_backend, args.eval_kv, args.dry_run, full_audit, spawn_server=use_srv, fast_qa_gate=args.fast_qa_gate, rag_embed=args.rag_embed)

    if "branch_think" in stages:
        _run_cmd(
            f"branch_think cold-start SFT ({args.think_sft_steps} steps, {args.think_sft_file}, off SFT anchor)",
            [
                shale, "--train", w(str(think_data)), w(str(bpe)), w(str(think_sft_pfx)),
                "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", pt_theta, "--steps", str(args.think_sft_steps),
                "--eval-every", "100", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0", *fr_flag,
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", "3e-5", "--min-lr", "3e-6", "--lr-sched", "cosine",
                "--init-from", w(str(sft_fp32)),
            ],
            repo, args.dry_run,
        )
        _run_cmd(
            f"branch_think CREMA RLVR ({args.grpo_rounds}x{args.grpo_steps_per_round}, beta={args.crema_beta})",
            build_branch_think_grpo_cmd(
                shale=shale, think_sft_pfx=think_sft_pfx, bpe=bpe, rlvr_dir=data / "rlvr",
                grpo_dir=grpo_dir, abstain_rlvr=abstain_rlvr, hint_faith_rlvr=hint_faith_rlvr,
                hint_faith_frac=args.hint_faith_frac, sft_data=sft_data,
                grpo_rounds=args.grpo_rounds, grpo_steps_per_round=args.grpo_steps_per_round,
                pt_theta=pt_theta, crema_beta=args.crema_beta, fr_flag=fr_flag, fs_opsd=args.fs_opsd,
            ),
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("branch_think", shale, think_t158, bpe, rag_open, eval_qa_dir, eval_res_dir / f"{tag}_branch_think_qa.json",
                     repo, args.eval_backend, args.eval_kv, args.dry_run, full_audit, spawn_server=use_srv, think_eval=True, fast_qa_gate=args.fast_qa_gate, rag_embed=args.rag_embed)

    merged_qa = eval_res_dir / f"{tag}_merged_qa.json"
    merged_aud = eval_res_dir / f"{tag}_merged_audit.json"
    if "ties_merge" in stages:
        grid = parse_weight_grid(args.ties_sweep)
        merged_qa, merged_aud = run_ties_merge_sweep(
            shale=shale, fmt_win=w, anchor_fp32=sft_fp32, chat_fp32=chat_fp32, think_fp32=think_fp32,
            merged_fp32=merged_fp32, merged_t158=merged_t158, bpe=bpe, rag_open=rag_open,
            eval_qa_dir=eval_qa_dir, eval_res_dir=eval_res_dir, tag=tag,
            density=args.ties_density, scale=args.ties_scale, weight_grid=grid,
            eval_backend=args.eval_backend, eval_kv=args.eval_kv, use_spawn_server=use_srv,
            full_audit=full_audit, repo=repo, dry_run=args.dry_run, run_cmd=_run_cmd, qa_gate=_qa_gate,
            fast_qa_gate=args.fast_qa_gate, rag_embed=args.rag_embed,
        )

    hybrid_qa = eval_res_dir / f"{tag}_hybrid_qa.json"
    hybrid_aud = eval_res_dir / f"{tag}_hybrid_audit.json"
    if "hybrid_tune" in stages:
        _run_cmd(
            f"hybrid_tune ({args.hybrid_steps} steps, lr={args.hybrid_lr}, {args.hybrid_file})",
            [
                shale, "--train", w(str(hybrid_data)), w(str(bpe)), w(str(hybrid_pfx)),
                "--sft", "--size", "moe1.5b", "--batch", "2", "--seq-len", "2048", "--grad-accum", "16",
                "--rope-theta", pt_theta, "--steps", str(args.hybrid_steps),
                "--eval-every", "25", "--ckpt-every", "0", "--eval-corpus", w(str(val_bal)),
                "--grad-ckpt", "--sac-full", "2", "--opt", "normuon",
                "--moe-pe-steps", "3", "--moe-bias-lr", "0", *fr_flag,
                "--qknorm", "--vres", "--softcap", "--attnres", "--qat", "--rho-keep", "1.0",
                "--lr", str(args.hybrid_lr), "--min-lr", "5e-7", "--lr-sched", "cosine",
                "--init-from", w(str(merged_fp32)),
            ],
            repo, args.dry_run,
        )
        if qa_gate:
            _qa_gate("hybrid_tune", shale, hybrid_t158, bpe, rag_open, eval_qa_dir, hybrid_qa,
                     repo, args.eval_backend, args.eval_kv, args.dry_run, full_audit, spawn_server=use_srv, rag_embed=args.rag_embed)

    if "eval" in stages:
        if args.no_promote_best or not ("ties_merge" in stages and "hybrid_tune" in stages and qa_gate):
            win = {"name": "hybrid" if hybrid_t158.exists() or "hybrid_tune" in stages else "merged",
                   "model": hybrid_t158 if (hybrid_t158.exists() or "hybrid_tune" in stages) else merged_t158,
                   "qa": hybrid_qa, "audit": hybrid_aud}
        else:
            win = select_best_candidate(merged_t158, merged_qa, merged_aud, hybrid_t158, hybrid_qa, hybrid_aud, args.dry_run)
        final_t158 = Path(win["model"])
        _run_cmd("eval: base --eval", [shale, "--eval", w(str(final_t158)), w(str(bpe)), w(str(val_bal))], repo, args.dry_run)
        _run_cmd(
            "eval: --eval-useful --rag (real OOD slice)",
            [shale, "--eval-useful", w(str(final_t158)), w(str(bpe)), w(str(val_bal)), w(str(val_ood)), "--rag", w(str(rag_open)), "--chat-fmt"],
            repo, args.dry_run,
        )
        norag_cmd = [
            sys.executable, "scripts/eval/run_qa_eval.py", "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
            "--eval-dir", str(eval_qa_dir), "--tasks", "nq_open", "--backend", args.eval_backend, "--kv", args.eval_kv,
            "--allow-gpu", "--out", str(eval_res_dir / f"{tag}_final_qa_norag.json"),
        ]
        if use_srv:
            norag_cmd.append("--spawn-server")
        _run_cmd("eval: qa (no-RAG, nq_open only)", norag_cmd, repo, args.dry_run)
        if not qa_gate or not win["qa"].exists():
            _qa_gate("final_rag", shale, final_t158, bpe, rag_open, eval_qa_dir,
                     eval_res_dir / f"{tag}_final_qa_rag.json", repo, args.eval_backend, args.eval_kv,
                     args.dry_run, full_audit, spawn_server=use_srv, rag_embed=args.rag_embed)
        else:
            print(f"\n[REUSE] Winning stage QA JSON already computed: {win['qa']}")
        gen_cmd = [
            sys.executable, "scripts/eval/run_generalist_eval.py", "--shale", shale, "--model", str(final_t158),
            "--bpe", str(bpe), "--eval-dir", str(data / "evals"), "--rlvr-dir", str(data / "rlvr"),
            "--suite", "fast", "--backend", args.eval_backend, "--kv", args.eval_kv, "--chat-fmt",
            "--out", str(eval_res_dir / f"{tag}_final_gen.json"),
        ]
        if use_srv:
            gen_cmd.append("--spawn-server")
        _run_cmd("eval: generalist", gen_cmd, repo, args.dry_run)
        t2_cmd = [
            sys.executable, "scripts/eval/run_tier2_eval.py", "--shale", shale, "--model", str(final_t158),
            "--bpe", str(bpe), "--tier2-dir", str(data / "evals" / "tier2"), "--suite", "fast",
            "--backend", args.eval_backend, "--kv", args.eval_kv, "--allow-gpu", "--chat-fmt",
            "--out", str(eval_res_dir / f"{tag}_final_t2.json"),
        ]
        if use_srv:
            t2_cmd.append("--spawn-server")
        _run_cmd("eval: tier2", t2_cmd, repo, args.dry_run)
        _run_cmd(
            "eval: honesty + claim pairs",
            [sys.executable, "scripts/eval/run_honesty_probe.py", "--shale", shale, "--model", str(final_t158),
             "--bpe", str(bpe), "--probe", str(honesty24), "--claim-pairs", str(claim12),
             "--backend", "rdna3_burst", "--allow-gpu", "--chat-fmt",
             "--out", str(eval_res_dir / f"{tag}_final_honesty.json")],
            repo, args.dry_run,
        )
        fuzz_cmd = [
            sys.executable, "scripts/eval/fuzz_conversations.py", "--spawn-server",
            "--shale", shale, "--model", str(final_t158),
            "--bpe", str(bpe), "--rag", str(rag_open), "--rag-k", "3",
            "--eval-dir", str(eval_qa_dir),
            "--backend", args.eval_backend, "--kv", args.eval_kv, "--allow-gpu",
            "--out", str(eval_res_dir / f"{tag}_final_fuzz.json"),
        ]
        if args.rag_embed:
            fuzz_cmd += ["--rag-embed", args.rag_embed]
        _run_cmd("eval: 100-conv fuzz + organic chat", fuzz_cmd, repo, args.dry_run)
        run_posttrain_extra_gates(
            shale=shale, final_t158=final_t158, bpe=bpe, data=data, eval_res_dir=eval_res_dir,
            tag=tag, eval_backend=args.eval_backend, eval_kv=args.eval_kv, repo=repo,
            dry_run=args.dry_run, run_think_say=not args.no_think_say_gate,
            run_niah4096=(args.cooldown_seq_len >= 4096), run_niah8192=(args.cooldown_seq_len >= 8192), use_srv=use_srv,
            rag_open=rag_open, rag_embed=args.rag_embed, rag_k=3, run_cmd=_run_cmd,
            sft_fp32=sft_fp32, chat_fp32=chat_fp32, think_sft_fp32=Path(f"{think_sft_pfx}_fp32.sil"),
            think_fp32=think_fp32, orpo_data=orpo_data,
        )

    print("\n[POSTTRAIN-PIPE] DONE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
