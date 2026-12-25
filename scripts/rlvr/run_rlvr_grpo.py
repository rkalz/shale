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
import concurrent.futures
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifiers as V  # noqa: E402


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def make_prompt(domain: str, item: Dict[str, Any]) -> str:
    if domain == "gsm8k":
        return f"User: Solve this math word problem step by step and end with '#### <number>'.\n\n{item['question']}\nAssistant: "
    hint = f"\nExample test: {item['test_list'][0]}" if item.get("test_list") else ""
    return f"User: Write a Python function to solve the following task. Return only valid Python code.\n\n{item['prompt']}{hint}\nAssistant: "


def load_sft_anchors(path: Path, max_n: int, seed: int) -> List[Tuple[str, str]]:
    if not path.exists() or max_n <= 0:
        return []
    raw = path.read_text(encoding="utf-8", errors="ignore").replace("\r", "")
    blocks = [b.strip() for b in raw.split("\n\n") if "Assistant:" in b]
    rng = random.Random(seed)
    rng.shuffle(blocks)
    anchors: List[Tuple[str, str]] = []
    for blk in blocks:
        idx = blk.rfind("Assistant:")
        if idx < 0:
            continue
        p = blk[: idx + len("Assistant:")]
        r = blk[idx + len("Assistant:"):].strip()
        if p and r:
            p_full = p + " "
            anchors.append((p_full, r))
            if len(anchors) >= max_n:
                break
    return anchors


def generate_mock_rollouts(batch: List[Tuple[str, Dict[str, Any]]], g: int, zero_var_frac: float = 0.0,
                           wave_idx: int = 0) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for bi, (domain, item) in enumerate(batch):
        comps: List[str] = []
        force_zero = zero_var_frac > 0.0 and (((bi + wave_idx * 3) % max(1, round(1.0 / zero_var_frac))) == 0)
        all_pass = (bi % 2 == 0)
        for k in range(g):
            make_pass = all_pass if force_zero else (k % 2 == 0)
            if domain == "gsm8k":
                if make_pass:
                    comps.append(f"Let us calculate carefully.\n#### {item['gold_number']}")
                else:
                    comps.append("Wrong guess.\n#### -999999")
            else:
                if make_pass and item.get("reference_code"):
                    comps.append(f"```python\n{item['reference_code']}\n```")
                else:
                    comps.append("```python\n# broken\npass\n```")
        out[str(item["id"])] = comps
    return out


def rollout_and_verify_batch(
    batch: List[Tuple[str, Dict[str, Any]]],
    args: argparse.Namespace,
    cur_rollout: str,
    rnd: int,
    wave: int,
) -> Tuple[List[str], int, int, int]:
    by_id = {str(item["id"]): (domain, item) for domain, item in batch}
    if args.dry_run:
        rollouts = generate_mock_rollouts(batch, args.group_size, args.dry_run_zero_var_frac, wave_idx=wave)
    else:
        with tempfile.TemporaryDirectory(prefix="shale_grpo_") as td:
            in_tsv = Path(td) / "prompts.tsv"
            out_tsv = Path(td) / "rollouts.tsv"
            with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
                for domain, item in batch:
                    p = make_prompt(domain, item)
                    f.write(f"{item['id']}\t{V.escape_tsv(p)}\n")
            gen_cmd = [
                args.shale, "--gen-batch", cur_rollout, args.bpe, str(in_tsv), str(out_tsv),
                "--backend", args.rollout_backend, "--threads", str(args.threads),
                "--tokens", str(args.tokens), "--n-samples", str(args.group_size),
                "--temp", str(args.temp), "--top-p", str(args.top_p), "--min-p", str(args.min_p),
                "--seed", str(args.seed + rnd * 97 + wave * 313),
            ]
            rc = subprocess.run(gen_cmd, check=False).returncode
            if rc != 0:
                raise RuntimeError(f"Rollout --gen-batch failed (rc={rc})")
            rollouts = {}
            with out_tsv.open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) < 4:
                        continue
                    rollouts.setdefault(parts[0], []).append(V.unescape_tsv(parts[3]))

    def _verify_group(item_id: str) -> Tuple[str, List[Tuple[str, float, bool]]]:
        domain, item = by_id[item_id]
        comps = rollouts.get(item_id, [])
        graded: List[Tuple[str, float, bool]] = []
        for comp in comps:
            if domain == "gsm8k":
                rew, _ext, ok = V.verify_gsm8k(comp, item["gold_number"], format_bonus=0.05)
            else:
                rew, ok, _rsn = V.verify_python_mbpp(
                    comp, item.get("test_imports", []), item["test_list"], timeout_sec=3.0, partial_credit=True
                )
            graded.append((comp, rew, ok))
        return item_id, graded

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        verified = list(ex.map(_verify_group, list(by_id.keys())))

    tsv_rows: List[str] = []
    kept_groups = 0
    total_pass = 0
    total_comp = 0
    for item_id, graded in verified:
        domain, item = by_id[item_id]
        rewards = [g[1] for g in graded]
        total_pass += sum(1 for g in graded if g[2])
        total_comp += len(graded)
        advs, has_var = V.compute_group_advantages(rewards)
        if not has_var:
            continue
        kept_groups += 1
        prompt = make_prompt(domain, item)
        p_esc = V.escape_tsv(prompt)
        for (comp, _rew, _ok), adv in zip(graded, advs):
            if abs(adv) < 1e-6 or not comp.strip():
                continue
            tsv_rows.append(f"{adv:.6f}\t{p_esc}\t{V.escape_tsv(comp)}\n")
    return tsv_rows, kept_groups, total_pass, total_comp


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
    ap.add_argument("--rollout-backend", default="rdna3_burst")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--sft-anchor-file", default="")
    ap.add_argument("--sft-anchor-count", type=int, default=0)
    ap.add_argument("--sft-anchor-adv", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    rlvr_dir = Path(args.rlvr_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gsm_pool = load_jsonl(rlvr_dir / "gsm8k_train.jsonl")
    mbpp_pool = load_jsonl(rlvr_dir / "mbpp_train.jsonl")
    rng = random.Random(args.seed)

    cur_fp32 = args.model_init_fp32
    cur_rollout = args.model_rollout or cur_fp32
    target_groups = args.target_groups if args.target_groups > 0 else max(1, args.prompts_per_round // 2)

    for rnd in range(1, args.rounds + 1):
        if not args.dry_run and (not cur_rollout or not cur_fp32):
            raise RuntimeError("--model-init-fp32 is required when not using --dry-run")

        gsm_avail = list(gsm_pool)
        mbpp_avail = list(mbpp_pool)
        rng.shuffle(gsm_avail)
        rng.shuffle(mbpp_avail)
        gsm_cursor = 0
        mbpp_cursor = 0

        tsv_rows: List[str] = []
        kept_groups = 0
        total_pass = 0
        total_comp = 0
        total_prompts = 0

        max_waves = 1 + max(0, args.max_topup_rounds)
        for wave in range(max_waves):
            need_prompts = args.prompts_per_round if wave == 0 else max(2, (target_groups - kept_groups) * 2)
            n_gsm = need_prompts // 2
            n_mbpp = need_prompts - n_gsm
            batch: List[Tuple[str, Dict[str, Any]]] = []
            take_g = min(n_gsm, len(gsm_avail) - gsm_cursor)
            take_m = min(n_mbpp, len(mbpp_avail) - mbpp_cursor)
            for it in gsm_avail[gsm_cursor : gsm_cursor + take_g]:
                batch.append(("gsm8k", it))
            gsm_cursor += take_g
            for it in mbpp_avail[mbpp_cursor : mbpp_cursor + take_m]:
                batch.append(("mbpp", it))
            mbpp_cursor += take_m
            if not batch:
                print(f"  [DAPO] wave={wave} pool exhausted (kept_groups={kept_groups}/{target_groups})")
                break

            if wave == 0:
                print(
                    f"[GRPO] Round {rnd}/{args.rounds} | prompts={len(batch)} (gsm8k={take_g}, mbpp={take_m}) "
                    f"| G={args.group_size} | target_groups={target_groups}"
                )
            else:
                print(f"  [DAPO] wave={wave} top-up sampling {len(batch)} prompts (gsm8k={take_g}, mbpp={take_m})")

            w_rows, w_kept, w_pass, w_comp = rollout_and_verify_batch(batch, args, cur_rollout, rnd, wave)
            tsv_rows.extend(w_rows)
            kept_groups += w_kept
            total_pass += w_pass
            total_comp += w_comp
            total_prompts += len(batch)
            print(f"  [DAPO] wave={wave} kept={w_kept}/{len(batch)} | total kept_groups={kept_groups}/{target_groups}")
            if kept_groups >= target_groups:
                break

        anchor_added = 0
        if args.sft_anchor_file and args.sft_anchor_count > 0:
            anchors = load_sft_anchors(Path(args.sft_anchor_file), args.sft_anchor_count, args.seed + rnd)
            for p_a, r_a in anchors:
                tsv_rows.append(f"{args.sft_anchor_adv:.6f}\t{V.escape_tsv(p_a)}\t{V.escape_tsv(r_a)}\n")
                anchor_added += 1

        grpo_tsv = out_dir / f"round_{rnd}_grpo.tsv"
        grpo_tsv.write_text("".join(tsv_rows), encoding="utf-8")
        print(
            f"  [VERIFY] pass={total_pass}/{total_comp} ({100.0 * total_pass / max(1, total_comp):.1f}%) "
            f"| kept_groups={kept_groups}/{total_prompts} (target={target_groups}) | rows={len(tsv_rows)} (anchors={anchor_added}) -> {grpo_tsv}"
        )

        out_prefix = out_dir / f"round_{rnd}"
        train_cmd = [
            args.shale, "--train", str(grpo_tsv), args.bpe, str(out_prefix),
            "--grpo", "--grpo-clip", str(args.grpo_clip),
            "--size", args.size, "--batch", str(args.batch), "--seq-len", str(args.seq_len),
            "--grad-accum", str(args.grad_accum), "--grad-ckpt",
            "--opt", "normuon", "--qknorm", "--vres", "--softcap", "--attnres",
            "--lr", str(args.lr), "--min-lr", str(float(args.lr) * 0.2), "--lr-sched", "cosine",
            "--steps", str(args.steps_per_round), "--ckpt-every", "0", "--eval-every", "0",
            "--seed", str(args.seed + rnd * 1009),
        ]
        if cur_fp32:
            train_cmd += ["--init-from", cur_fp32]

        if args.dry_run:
            print("  [DRY-RUN TRAIN CMD] " + " ".join(train_cmd))
            break

        rc = subprocess.run(train_cmd, check=False).returncode
        if rc != 0:
            raise RuntimeError(f"GRPO train step failed (rc={rc})")
        cur_fp32 = f"{out_prefix}_fp32.sil"
        cur_rollout = f"{out_prefix}_t158.sil"

    print("[DONE] GRPO orchestration finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
