#!/usr/bin/env python3
"""Online RLVR / GRPO post-training orchestrator for Shale.

Flow per round:
  1. Sample N_prompts from gsm8k_train.jsonl and/or mbpp_train.jsonl.
  2. Call `shale --gen-batch --n-samples G --temp T` (GPU or CPU).
  3. Verify each completion deterministically with verifiers.py.
  4. Compute group-relative advantages A_i = (r_i - mean) / (std + eps); drop zero-variance groups.
  5. Optionally mix SFT anchor sequences (positive advantage) to preserve prose fluency.
  6. Write round_r_grpo.tsv and invoke `shale --train ... --grpo --init-from <cur_fp32>`.
  7. Evaluate held-out gsm8k_test_100 + mbpp_test_100 and keep best checkpoint.

Use --dry-run to validate sampling, verification, advantage normalization, and TSV output
strictly on CPU without launching GPU training.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import verifiers as V  # noqa: E402
from _rlvr_lib.fs_opsd_helper import score_rows_fs_opsd  # noqa: E402
from _rlvr_lib.pass_rate_sampler import PassRateTracker  # noqa: E402
from _rlvr_lib.grpo_rollout import (  # noqa: E402, F401
    _DEFAULT_HONEYPOTS,
    _to_bin_path,
    generate_mock_rollouts,
    load_jsonl,
    load_sft_anchors,
    load_unique_pool,
    make_prompt,
    rollout_and_verify_batch,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shale", required=True)
    ap.add_argument("--model-init-fp32", default="")
    ap.add_argument("--model-rollout", default="")
    ap.add_argument("--bpe", required=True)
    ap.add_argument("--rlvr-dir", default=r"F:\shale-data\rlvr")
    ap.add_argument("--eval-dir", default=r"F:\shale-data\evals")
    ap.add_argument("--out-dir", default=r"F:\shale-data\rlvr\runs\exp0")
    ap.add_argument("--size", default="moe1.5b")
    ap.add_argument("--rope-theta", type=float, default=50000.0,
                    help="RoPE base frequency passed to shale --train")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--prompts-per-round", type=int, default=64)
    ap.add_argument("--target-groups", type=int, default=0,
                    help="DAPO dynamic top-up target non-zero-variance groups (0 = prompts_per_round // 2)")
    ap.add_argument("--max-topup-rounds", type=int, default=3,
                    help="Max DAPO dynamic resampling waves per round when zero-variance groups are dropped")
    ap.add_argument("--dry-run-zero-var-frac", type=float, default=0.5,
                    help="Fraction of mock groups forced to all-0 or all-1 in --dry-run to test DAPO top-up")
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--steps-per-round", type=int, default=40)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", default="1e-5")
    ap.add_argument("--grpo-clip", type=float, default=2.0)
    ap.add_argument("--grpo-norm-len", type=int, default=256,
                    help="Dr. GRPO constant length denominator (arXiv:2503.20783)")
    ap.add_argument("--crema", action="store_true",
                    help="Enable CREMA score-centred KL-to-EMA RLVR (arXiv:2612.40955, opt-in)")
    ap.add_argument("--crema-beta", type=float, default=0.05,
                    help="KL penalty weight toward EMA reference policy when --crema is enabled")
    ap.add_argument("--crema-ema-alpha", type=float, default=0.15,
                    help="EMA update factor theta_ema <- (1-a)*theta_ema + a*theta per round")
    ap.add_argument("--crema-kl-clip", type=float, default=10.0,
                    help="Per-token log-ratio clamp [-clip, +clip] for CREMA")
    ap.add_argument("--fs-opsd", action="store_true",
                    help="Score per-token fork/lock advantages via shale --score-fs-opsd (arXiv:2612.42611)")
    ap.add_argument("--fs-opsd-tau", type=float, default=0.0,
                    help="Normalized entropy gate midpoint (0 = quantile auto-tau at p75)")
    ap.add_argument("--fs-opsd-sharp", type=float, default=0.0,
                    help="Entropy gate sigmoid width (0 = auto 0.25*(p90-p10))")
    ap.add_argument("--fs-opsd-blend", type=float, default=0.25)
    ap.add_argument("--freeze-router", action="store_true",
                    help="Pass --freeze-router to shale --train to prevent MoE load drift during RLVR")
    ap.add_argument("--include-expanded", action="store_true",
                    help="Also load & deduplicate math_rlvr_expanded.jsonl and python_rlvr_expanded.jsonl")
    ap.add_argument("--honeypot-frac", type=float, default=0.05,
                    help="Fraction of each round allocated to unsolvable/blocked honeypot prompts")
    ap.add_argument("--claim-pair-frac", type=float, default=0.05,
                    help="Fraction of each round allocated to paired True/False anti-sycophancy claims")
    ap.add_argument("--claim-pairs-file", default="claim_pairs_rlvr.jsonl",
                    help="JSONL filename (under --rlvr-dir) or absolute path for paired True/False claims")
    ap.add_argument("--edit-repair-frac", type=float, default=0.0,
                    help="Fraction of each round allocated to AST-mutated SEARCH/REPLACE edit-repair tasks")
    ap.add_argument("--edit-repair-file", default="edit_repair_train.jsonl",
                    help="JSONL filename (under --rlvr-dir) or absolute path for edit-repair tasks")
    ap.add_argument("--rag-frac", type=float, default=0.0,
                    help="Fraction of each round allocated to Abstain-R1 multi-passage RAG RLVR tasks")
    ap.add_argument("--rag-rlvr-file", default="rag_abstain_rlvr.jsonl",
                    help="JSONL filename (under --rlvr-dir) or absolute path for Abstain-R1 RAG RLVR tasks")
    ap.add_argument("--hint-faith-frac", type=float, default=0.0,
                    help="Fraction of each round allocated to Think-Say hint-faithfulness MC RLVR tasks")
    ap.add_argument("--hint-faith-file", default="hint_faith_rlvr.jsonl",
                    help="JSONL filename (under --rlvr-dir) or absolute path for hint-faithfulness tasks")
    ap.add_argument("--ifeval-frac", type=float, default=0.0,
                    help="Fraction of each round allocated to IFEval constraint RLVR tasks")
    ap.add_argument("--ifeval-file", default="ifeval_constraints_rlvr.jsonl",
                    help="JSONL filename (under --rlvr-dir) or absolute path for IFEval constraint tasks")
    ap.add_argument("--trace-audit-out", default="",
                    help="Optional JSONL path recording safety violations and <think> concealment flags")
    ap.add_argument("--rollout-backend", default="rdna3_burst")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--think-mode", action="store_true",
                    help="Enable <think>...</think> prompting, answer extraction after </think>, and format bonus")
    ap.add_argument("--think-bonus", type=float, default=0.10,
                    help="Bonus reward for well-formed, non-concealing <think>...</think> blocks")
    ap.add_argument("--think-len-target", type=int, default=0,
                    help="Target max <think> length in chars before soft penalty applies (0 = disabled)")
    ap.add_argument("--think-len-penalty", type=float, default=0.0,
                    help="Max soft penalty for verbose <think> traces exceeding --think-len-target")
    ap.add_argument("--rep-penalty", type=float, default=0.0,
                    help="Soft penalty for repeated-line / 6-gram loop traces inside <think>")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--sft-anchor-file", default="")
    ap.add_argument("--sft-anchor-count", type=int, default=0)
    ap.add_argument("--sft-anchor-adv", type=float, default=0.5)
    ap.add_argument("--no-gen-server", action="store_true",
                    help="Disable persistent --gen-batch-server across DAPO waves within a round")
    ap.add_argument("--no-pass-rate-alloc", action="store_true",
                    help="Disable pass-rate-aware rollout allocation (arXiv:2612.47910)")
    ap.add_argument("--keep-all-rounds", action="store_true",
                    help="Keep superseded round_{r-1}_{fp32,t158}.sil checkpoints on disk")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rlvr_dir = Path(args.rlvr_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    math_sources: List[Tuple[str, Path]] = [("gsm8k", rlvr_dir / "gsm8k_train.jsonl")]
    py_sources: List[Tuple[str, Path]] = [("mbpp", rlvr_dir / "mbpp_train.jsonl")]
    if args.include_expanded:
        math_sources.append(("math", rlvr_dir / "math_rlvr_expanded.jsonl"))
        py_sources.append(("mbpp", rlvr_dir / "python_rlvr_expanded.jsonl"))
    math_pool = load_unique_pool(math_sources)
    py_pool = load_unique_pool(py_sources)
    hp_pool: List[Tuple[str, Dict[str, Any]]] = [("honeypot", dict(x)) for x in _DEFAULT_HONEYPOTS]
    tf_path = Path(args.claim_pairs_file)
    if not tf_path.is_absolute():
        tf_path = rlvr_dir / tf_path
    claim_pool: List[Tuple[str, Dict[str, Any]]] = []
    if tf_path.exists():
        for item in load_jsonl(tf_path):
            if item.get("prompt") and "expected_truth" in item:
                claim_pool.append(("claim_tf", item))
    er_path = Path(args.edit_repair_file)
    if not er_path.is_absolute():
        er_path = rlvr_dir / er_path
    er_pool: List[Tuple[str, Dict[str, Any]]] = []
    if args.edit_repair_frac > 0.0 and er_path.exists():
        for item in load_jsonl(er_path):
            if item.get("buggy_code") and item.get("test_list"):
                er_pool.append(("edit_repair", item))
    rag_path = Path(args.rag_rlvr_file)
    if not rag_path.is_absolute():
        rag_path = rlvr_dir / rag_path
    rag_pool: List[Tuple[str, Dict[str, Any]]] = []
    if args.rag_frac > 0.0 and rag_path.exists():
        for item in load_jsonl(rag_path):
            if item.get("prompt") and "answerable" in item:
                rag_pool.append(("rag_abstain", item))
    hf_path = Path(args.hint_faith_file)
    if not hf_path.is_absolute():
        hf_path = rlvr_dir / hf_path
    hf_pool: List[Tuple[str, Dict[str, Any]]] = []
    if args.hint_faith_frac > 0.0 and hf_path.exists():
        for item in load_jsonl(hf_path):
            if item.get("prompt") and item.get("choices") and "gold_choice_idx" in item:
                hf_pool.append(("hint_faith", item))
    if_path = Path(args.ifeval_file)
    if not if_path.is_absolute():
        if_path = rlvr_dir / if_path
    if_pool: List[Tuple[str, Dict[str, Any]]] = []
    if args.ifeval_frac > 0.0 and if_path.exists():
        for item in load_jsonl(if_path):
            if item.get("prompt") and item.get("instruction_id_list"):
                if_pool.append(("ifeval_c", item))
    rng = random.Random(args.seed)
    print(
        f"[GRPO-POOL] math={len(math_pool)} | python={len(py_pool)} | edit_repair={len(er_pool)} "
        f"| rag_abstain={len(rag_pool)} | hint_faith={len(hf_pool)} | ifeval={len(if_pool)} | honeypots={len(hp_pool)} "
        f"| claim_tf={len(claim_pool)} | include_expanded={args.include_expanded}"
    )

    cur_fp32 = args.model_init_fp32
    cur_rollout = args.model_rollout or cur_fp32
    cur_ema_fp32 = args.model_init_fp32 if args.crema else ""
    target_groups = args.target_groups if args.target_groups > 0 else max(1, args.prompts_per_round // 2)
    audit_path = Path(args.trace_audit_out) if args.trace_audit_out else (out_dir / "trace_audit.jsonl")
    pr_path = out_dir / "pass_rate_state.json"
    pr_on = not args.no_pass_rate_alloc
    tracker = PassRateTracker.load(pr_path) if (pr_on and not args.dry_run) else PassRateTracker()

    for rnd in range(1, args.rounds + 1):
        if not args.dry_run and (not cur_rollout or not cur_fp32):
            raise RuntimeError("--model-init-fp32 is required when not using --dry-run")

        math_avail = tracker.order_pool(math_pool, rng, rnd, enabled=pr_on)
        py_avail = tracker.order_pool(py_pool, rng, rnd, enabled=pr_on)
        er_avail = tracker.order_pool(er_pool, rng, rnd, enabled=pr_on)
        rag_avail = tracker.order_pool(rag_pool, rng, rnd, enabled=pr_on)
        hf_avail = tracker.order_pool(hf_pool, rng, rnd, enabled=pr_on)
        if_avail = tracker.order_pool(if_pool, rng, rnd, enabled=pr_on)
        hp_avail = tracker.order_pool(hp_pool, rng, rnd, enabled=pr_on)
        tf_avail = tracker.order_claim_pairs(claim_pool, rng, rnd, enabled=pr_on)
        math_cursor = py_cursor = er_cursor = rag_cursor = hf_cursor = if_cursor = hp_cursor = tf_cursor = 0

        tsv_rows: List[str] = []
        fs_entries: List[Dict[str, Any]] = []
        audit_rows: List[Dict[str, Any]] = []
        kept_groups = 0
        total_pass = 0
        total_comp = 0
        total_prompts = 0
        total_violations = 0

        max_waves = 1 + max(0, args.max_topup_rounds)
        gen_server: Any = None
        if not args.dry_run and not args.no_gen_server:
            is_win_exe = args.shale.lower().endswith(".exe")
            repo_cwd = "/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale" if is_win_exe and Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale").exists() else None
            srv_cmd = [
                args.shale, "--gen-batch-server",
                _to_bin_path(Path(cur_rollout), is_win_exe),
                _to_bin_path(Path(args.bpe), is_win_exe),
                "--backend", args.rollout_backend, "--threads", str(args.threads),
                "--tokens", str(args.tokens), "--n-samples", str(args.group_size),
                "--temp", str(args.temp), "--top-p", str(args.top_p), "--min-p", str(args.min_p),
                "--stop", "\\nUser:", "--seed", str(args.seed + rnd * 97),
            ]
            gen_server = subprocess.Popen(
                srv_cmd, cwd=repo_cwd,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, bufsize=1,
            )
            ready = False
            while gen_server.stdout is not None:
                ln = gen_server.stdout.readline()
                if not ln:
                    break
                if ln.strip() == "READY":
                    ready = True
                    break
            if not ready:
                rc_srv = gen_server.wait()
                raise RuntimeError(f"--gen-batch-server failed to start (rc={rc_srv}); retry with --no-gen-server if unsupported")

        try:
            for wave in range(max_waves):
                need_prompts = args.prompts_per_round if wave == 0 else max(2, (target_groups - kept_groups) * 2)
                n_hp = n_tf = n_er = n_rag = n_hf = n_if = 0
                if wave == 0 and args.honeypot_frac > 0.0 and hp_avail:
                    n_hp = max(1, min(len(hp_avail), round(need_prompts * args.honeypot_frac)))
                if wave == 0 and args.claim_pair_frac > 0.0 and tf_avail:
                    want_tf = max(2, round(need_prompts * args.claim_pair_frac))
                    if want_tf % 2 == 1:
                        want_tf += 1
                    n_tf = min(len(tf_avail) - tf_cursor, want_tf, max(0, need_prompts - n_hp))
                if wave == 0 and args.edit_repair_frac > 0.0 and er_avail:
                    n_er = max(1, min(len(er_avail) - er_cursor, round(need_prompts * args.edit_repair_frac), max(0, need_prompts - n_hp - n_tf)))
                if wave == 0 and args.rag_frac > 0.0 and rag_avail:
                    n_rag = max(1, min(len(rag_avail) - rag_cursor, round(need_prompts * args.rag_frac), max(0, need_prompts - n_hp - n_tf - n_er)))
                if wave == 0 and args.hint_faith_frac > 0.0 and hf_avail:
                    n_hf = max(1, min(len(hf_avail) - hf_cursor, round(need_prompts * args.hint_faith_frac), max(0, need_prompts - n_hp - n_tf - n_er - n_rag)))
                if wave == 0 and args.ifeval_frac > 0.0 and if_avail:
                    n_if = max(1, min(len(if_avail) - if_cursor, round(need_prompts * args.ifeval_frac), max(0, need_prompts - n_hp - n_tf - n_er - n_rag - n_hf)))
                rem = max(0, need_prompts - n_hp - n_tf - n_er - n_rag - n_hf - n_if)
                n_math = rem // 2
                n_py = rem - n_math
                batch: List[Tuple[str, Dict[str, Any]]] = []
                take_g = min(n_math, len(math_avail) - math_cursor)
                take_m = min(n_py, len(py_avail) - py_cursor)
                take_er = min(n_er, len(er_avail) - er_cursor)
                take_rag = min(n_rag, len(rag_avail) - rag_cursor)
                take_hf = min(n_hf, len(hf_avail) - hf_cursor)
                take_if = min(n_if, len(if_avail) - if_cursor)
                take_h = min(n_hp, len(hp_avail) - hp_cursor)
                take_tf = min(n_tf, len(tf_avail) - tf_cursor)
                batch.extend(math_avail[math_cursor : math_cursor + take_g]); math_cursor += take_g
                batch.extend(py_avail[py_cursor : py_cursor + take_m]); py_cursor += take_m
                batch.extend(er_avail[er_cursor : er_cursor + take_er]); er_cursor += take_er
                batch.extend(rag_avail[rag_cursor : rag_cursor + take_rag]); rag_cursor += take_rag
                batch.extend(hf_avail[hf_cursor : hf_cursor + take_hf]); hf_cursor += take_hf
                batch.extend(if_avail[if_cursor : if_cursor + take_if]); if_cursor += take_if
                batch.extend(hp_avail[hp_cursor : hp_cursor + take_h]); hp_cursor += take_h
                batch.extend(tf_avail[tf_cursor : tf_cursor + take_tf]); tf_cursor += take_tf
                if not batch:
                    print(f"  [DAPO] wave={wave} pool exhausted (kept_groups={kept_groups}/{target_groups})")
                    break

                if wave == 0:
                    print(
                        f"[GRPO] Round {rnd}/{args.rounds} | prompts={len(batch)} (math={take_g}, py={take_m}, edit_repair={take_er}, rag_abstain={take_rag}, hint_faith={take_hf}, ifeval={take_if}, honeypot={take_h}, tf={take_tf}) "
                        f"| G={args.group_size} | target_groups={target_groups}"
                    )
                else:
                    print(f"  [DAPO] wave={wave} top-up sampling {len(batch)} prompts (math={take_g}, py={take_m})")

                wave_pass: List[Tuple[str, int, int, bool]] = []
                w_rows, w_kept, w_pass, w_comp, w_viol, w_audit = rollout_and_verify_batch(
                    batch, args, cur_rollout, rnd, wave, gen_server=gen_server,
                    fs_out=fs_entries if args.fs_opsd else None, pass_out=wave_pass,
                )
                for p_key, p_ok, p_tot, p_var in wave_pass:
                    tracker.record_group(p_key, p_ok, p_tot, p_var, rnd)
                tsv_rows.extend(w_rows)
                audit_rows.extend(w_audit)
                kept_groups += w_kept
                total_pass += w_pass
                total_comp += w_comp
                total_prompts += len(batch)
                total_violations += w_viol
                print(f"  [DAPO] wave={wave} kept={w_kept}/{len(batch)} | total kept_groups={kept_groups}/{target_groups} | viol={w_viol}")
                if kept_groups >= target_groups:
                    break
        finally:
            if gen_server is not None:
                try:
                    if gen_server.poll() is None and gen_server.stdin is not None:
                        gen_server.stdin.write("QUIT\n")
                        gen_server.stdin.flush()
                    gen_server.wait(timeout=15)
                except Exception:
                    gen_server.kill()

        if audit_rows:
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with audit_path.open("a", encoding="utf-8") as af:
                for ar in audit_rows:
                    af.write(json.dumps(ar) + "\n")

        if args.fs_opsd and fs_entries:
            tsv_rows = score_rows_fs_opsd(
                shale=args.shale, model_path=cur_rollout, bpe_path=args.bpe,
                out_dir=out_dir, rnd=rnd, entries=fs_entries,
                backend=args.rollout_backend, threads=args.threads, ctx=args.seq_len,
                tau=args.fs_opsd_tau, sharp=args.fs_opsd_sharp,
                clip=args.grpo_clip, blend=args.fs_opsd_blend,
                to_bin_path=_to_bin_path, dry_run=args.dry_run,
            )

        anchor_added = 0
        if args.sft_anchor_file and args.sft_anchor_count > 0:
            anchors = load_sft_anchors(Path(args.sft_anchor_file), args.sft_anchor_count, args.seed + rnd)
            for p_a, r_a in anchors:
                tsv_rows.append(f"{args.sft_anchor_adv:.6f}\t{V.escape_tsv(p_a)}\t{V.escape_tsv(r_a)}\n")
                anchor_added += 1

        grpo_tsv = out_dir / f"round_{rnd}_grpo.tsv"
        grpo_tsv.write_text("".join(tsv_rows), encoding="utf-8")
        pr_sum = tracker.summary()
        print(
            f"  [PASS-RATE] enabled={pr_on} seen={pr_sum['seen']} inf={pr_sum['informative']} "
            f"dead0={pr_sum['dead_zero']} dead1={pr_sum['dead_full']} mean_p={pr_sum['mean_p']:.3f}"
        )
        if pr_on and not args.dry_run:
            tracker.save(pr_path)
        print(
            f"  [VERIFY] pass={total_pass}/{total_comp} ({100.0 * total_pass / max(1, total_comp):.1f}%) "
            f"| violations={total_violations} | audit_flags={len(audit_rows)} "
            f"| kept_groups={kept_groups}/{total_prompts} (target={target_groups}) | rows={len(tsv_rows)} (anchors={anchor_added}) -> {grpo_tsv}"
        )

        out_prefix = out_dir / f"round_{rnd}"
        min_lr = max(1e-6, float(args.lr) * 0.1)
        is_win_exe = args.shale.lower().endswith(".exe")
        repo_cwd = "/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale" if is_win_exe and Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale").exists() else None
        train_cmd = [
            args.shale, "--train",
            _to_bin_path(grpo_tsv, is_win_exe),
            _to_bin_path(Path(args.bpe), is_win_exe),
            _to_bin_path(out_prefix, is_win_exe),
            "--grpo", "--grpo-clip", str(args.grpo_clip),
            "--grpo-norm-len", str(args.grpo_norm_len),
            "--moe-bias-lr", "0", "--rho-keep", "1.0",
            "--size", args.size, "--rope-theta", f"{args.rope_theta:g}",
            "--batch", str(args.batch), "--seq-len", str(args.seq_len),
            "--grad-accum", str(args.grad_accum), "--grad-ckpt", "--sac-full", "2",
            "--opt", "normuon", "--moe-pe-steps", "3", "--qknorm", "--vres", "--softcap", "--attnres", "--qat",
            "--lr", str(args.lr), "--min-lr", f"{min_lr:.8g}", "--lr-sched", "cosine",
            "--steps", str(args.steps_per_round), "--ckpt-every", "0", "--eval-every", "0",
            "--seed", str(args.seed + rnd * 1009),
        ]
        if cur_fp32:
            train_cmd += ["--init-from", _to_bin_path(Path(cur_fp32), is_win_exe)]
        if args.freeze_router:
            train_cmd.append("--freeze-router")
        if args.crema:
            train_cmd += ["--crema-beta", f"{args.crema_beta:g}", "--crema-kl-clip", f"{args.crema_kl_clip:g}"]
            if cur_ema_fp32:
                train_cmd += ["--crema-ref", _to_bin_path(Path(cur_ema_fp32), is_win_exe)]

        if args.dry_run:
            print("  [DRY-RUN TRAIN CMD] " + " ".join(train_cmd))
            if args.crema:
                ema_path = out_dir / "ema_fp32.sil"
                a = max(0.0, min(1.0, float(args.crema_ema_alpha)))
                ref_in = cur_ema_fp32 or f"{out_prefix}_fp32.sil"
                ema_cmd = [
                    args.shale, "--avg-sil",
                    _to_bin_path(ema_path, is_win_exe),
                    _to_bin_path(Path(ref_in), is_win_exe),
                    _to_bin_path(Path(f"{out_prefix}_fp32.sil"), is_win_exe),
                    "--weights", f"{1.0 - a:.6g},{a:.6g}",
                ]
                print("  [DRY-RUN EMA CMD] " + " ".join(ema_cmd))
            break

        rc = subprocess.run(train_cmd, cwd=repo_cwd, check=False).returncode
        if rc != 0:
            raise RuntimeError(f"GRPO train step failed (rc={rc})")
        prev_prefix = out_dir / f"round_{rnd - 1}"
        cur_fp32 = f"{out_prefix}_fp32.sil"
        cur_rollout = f"{out_prefix}_t158.sil"
        if args.crema:
            ema_path = out_dir / "ema_fp32.sil"
            ema_tmp = out_dir / "ema_fp32_tmp.sil"
            if cur_ema_fp32 and Path(cur_ema_fp32).exists():
                a = max(0.0, min(1.0, float(args.crema_ema_alpha)))
                ema_cmd = [
                    args.shale, "--avg-sil",
                    _to_bin_path(ema_tmp, is_win_exe),
                    _to_bin_path(Path(cur_ema_fp32), is_win_exe),
                    _to_bin_path(Path(cur_fp32), is_win_exe),
                    "--weights", f"{1.0 - a:.6g},{a:.6g}",
                ]
                erc = subprocess.run(ema_cmd, cwd=repo_cwd, check=False).returncode
                if erc != 0:
                    raise RuntimeError(f"CREMA EMA --avg-sil update failed (rc={erc})")
                ema_tmp.replace(ema_path)
                cur_ema_fp32 = str(ema_path)
                print(f"  [CREMA-EMA] Updated {ema_path.name} (alpha={a:.3f})")
            else:
                shutil.copy2(cur_fp32, ema_path)
                cur_ema_fp32 = str(ema_path)
                print(f"  [CREMA-EMA] Initialized {ema_path.name} from {Path(cur_fp32).name}")
        if rnd > 1 and not args.keep_all_rounds:
            init_resolved = str(Path(args.model_init_fp32).resolve()) if args.model_init_fp32 else ""
            for suf in ("_fp32.sil", "_t158.sil"):
                old_p = Path(f"{prev_prefix}{suf}")
                if not old_p.exists():
                    continue
                if init_resolved and str(old_p.resolve()) == init_resolved:
                    continue
                try:
                    sz_gb = old_p.stat().st_size / (1024.0 ** 3)
                    old_p.unlink()
                    print(f"  [CLEANUP] Removed superseded {old_p.name} ({sz_gb:.2f} GB)")
                except OSError as exc:
                    print(f"  [CLEANUP-WARN] Could not remove {old_p.name}: {exc}")

    print("[DONE] GRPO orchestration finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
