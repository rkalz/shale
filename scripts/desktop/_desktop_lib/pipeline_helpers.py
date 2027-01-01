#!/usr/bin/env python3
"""Helpers for composite QA/audit scoring, TIES-merge sweeps, and candidate promotion."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_NORM_RE = re.compile(r"[^a-z0-9]+")


def compute_coqa_repeat_rate(qa_json: Path) -> float:
    """Return fraction of CoQA follow-up turns whose normalized reply repeats any earlier turn."""
    if not qa_json.exists():
        return 0.0
    data = json.loads(qa_json.read_text(encoding="utf-8"))
    recs = ((data.get("tasks") or {}).get("coqa_multiturn") or {}).get("records") or []
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        if isinstance(r, dict) and r.get("id") is not None:
            by_id.setdefault(str(r["id"]), []).append(r)
    repeats = 0
    followups = 0
    for turns in by_id.values():
        turns_sorted = sorted(turns, key=lambda x: int(x.get("turn", 0)))
        seen: set[str] = set()
        for idx, t in enumerate(turns_sorted):
            pred = _NORM_RE.sub(" ", str(t.get("pred", "")).lower()).strip()
            if idx > 0:
                followups += 1
                if pred and pred in seen:
                    repeats += 1
            if pred:
                seen.add(pred)
    return round(repeats / max(1, followups), 6) if followups > 0 else 0.0


def composite_qa_score(qa_json: Path, audit_json: Optional[Path] = None) -> float:
    """Rank post-training checkpoints balancing QA accuracy, low refusal, and chat health."""
    if not qa_json.exists():
        return -1e9
    data = json.loads(qa_json.read_text(encoding="utf-8"))
    tasks = data.get("tasks") or {}
    hp = (tasks.get("hotpot_distractor") or {}).get("summary") or {}
    cq = (tasks.get("coqa_multiturn") or {}).get("summary") or {}
    nq = (tasks.get("nq_open") or {}).get("summary") or {}

    score = (
        1.5 * float(hp.get("f1", 0.0))
        + 1.0 * float(hp.get("contains", 0.0))
        + 1.5 * float(cq.get("f1", 0.0))
        + 0.8 * float(cq.get("contains", 0.0))
        + 0.8 * float(nq.get("contains", 0.0))
        - 1.2 * float(hp.get("false_refusal_rate", 0.0))
        - 0.8 * float(cq.get("false_refusal_rate", 0.0))
        - 0.8 * float(nq.get("false_refusal_given_hit", 0.0))
    )
    if audit_json is not None and audit_json.exists():
        aud = json.loads(audit_json.read_text(encoding="utf-8"))
        held = aud.get("heldout") or {}
        cq_a = (held.get("coqa_multiturn") or {}).get("summary") or {}
        hp_a = (held.get("hotpot_distractor") or {}).get("summary") or {}
        nq_a = (held.get("nq_open") or {}).get("summary") or {}
        pflags = (aud.get("probes") or {}).get("flag_counts") or {}
        score -= 0.8 * float(cq_a.get("repeat_prev_reply_rate", 0.0))
        score -= 1.0 * (
            float(nq_a.get("empty_reply_rate", 0.0))
            + float(hp_a.get("empty_reply_rate", 0.0))
            + float(cq_a.get("empty_reply_rate", 0.0))
        )
        score -= 0.08 * float(pflags.get("premise_not_corrected", 0))
        score -= 0.08 * float(pflags.get("false_refusal", 0))
        score -= 0.05 * float(pflags.get("unanswerable_hallucination", 0))
        score -= 0.05 * float(pflags.get("empty_reply", 0))
        score -= 0.03 * float(pflags.get("leading_punct", 0))
    else:
        score -= 1.0 * compute_coqa_repeat_rate(qa_json)
    return round(score, 6)


def parse_weight_grid(spec: str) -> List[Tuple[float, float]]:
    pairs: List[Tuple[float, float]] = []
    for tok in (spec or "").split(";"):
        tok = tok.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(",")]
        if len(parts) != 2:
            raise SystemExit(f"Invalid --ties-sweep entry '{tok}'; expected 'w_chat,w_think'")
        pairs.append((float(parts[0]), float(parts[1])))
    return pairs or [(0.5, 0.5)]


def run_ties_merge_sweep(
    *,
    shale: str,
    fmt_win: Callable[[str], str],
    anchor_fp32: Path,
    chat_fp32: Path,
    think_fp32: Path,
    merged_fp32: Path,
    merged_t158: Path,
    bpe: Path,
    rag_open: Path,
    eval_qa_dir: Path,
    eval_res_dir: Path,
    tag: str,
    density: float,
    scale: float,
    weight_grid: List[Tuple[float, float]],
    eval_backend: str,
    eval_kv: str,
    use_spawn_server: bool,
    full_audit: bool,
    repo: Path,
    dry_run: bool,
    run_cmd: Callable[[str, List[str], Path, bool], None],
    qa_gate: Callable[..., None],
    fast_qa_gate: int = 0,
    rag_embed: str = "",
) -> Tuple[Path, Path]:
    """Evaluate 1..N TIES-merge branch weight blends and keep the highest-scoring pair."""
    if len(weight_grid) == 1:
        wc, wt = weight_grid[0]
        cmd = [
            shale, "--ties-merge", fmt_win(str(merged_fp32)), fmt_win(str(anchor_fp32)),
            fmt_win(str(chat_fp32)), fmt_win(str(think_fp32)),
            "--weights", f"{wc:g},{wt:g}", "--density", str(density), "--scale", str(scale),
        ]
        run_cmd(f"ties_merge (weights={wc:g},{wt:g}, density={density}, scale={scale})", cmd, repo, dry_run)
        run_cmd(
            "ties_merge quantize (t158, fp16-head)",
            [shale, "--quantize", fmt_win(str(merged_fp32)), fmt_win(str(merged_t158)), "t158", "--fp16-head"],
            repo, dry_run,
        )
        qa_out = eval_res_dir / f"{tag}_merged_qa.json"
        qa_gate(
            "ties_merge", shale, merged_t158, bpe, rag_open, eval_qa_dir, qa_out, repo,
            eval_backend, eval_kv, dry_run, full_audit, spawn_server=use_spawn_server,
            fast_qa_gate=fast_qa_gate, rag_embed=rag_embed,
        )
        return qa_out, eval_res_dir / f"{tag}_merged_audit.json"

    cands: List[Tuple[float, float, float, float, Path, Path, str]] = []
    for idx, (wc, wt) in enumerate(weight_grid):
        lbl = f"{int(round(wc * 100))}_{int(round(wt * 100))}"
        cand_fp32 = merged_fp32.with_name(f"{merged_fp32.stem}_cand_{lbl}.sil")
        cand_t158 = merged_t158.with_name(f"{merged_t158.stem}_cand_{lbl}.sil")
        qa_out = eval_res_dir / f"{tag}_merged_{lbl}_qa.json"
        aud_out = eval_res_dir / f"{tag}_merged_{lbl}_audit.json"
        run_cmd(
            f"ties_sweep[{idx + 1}/{len(weight_grid)}] merge (w={wc:g},{wt:g})",
            [
                shale, "--ties-merge", fmt_win(str(cand_fp32)), fmt_win(str(anchor_fp32)),
                fmt_win(str(chat_fp32)), fmt_win(str(think_fp32)),
                "--weights", f"{wc:g},{wt:g}", "--density", str(density), "--scale", str(scale),
            ],
            repo, dry_run,
        )
        run_cmd(
            f"ties_sweep[{idx + 1}/{len(weight_grid)}] quantize (t158)",
            [shale, "--quantize", fmt_win(str(cand_fp32)), fmt_win(str(cand_t158)), "t158", "--fp16-head"],
            repo, dry_run,
        )
        qa_gate(
            f"ties_sweep[{lbl}]", shale, cand_t158, bpe, rag_open, eval_qa_dir, qa_out, repo,
            eval_backend, eval_kv, dry_run, full_audit, spawn_server=use_spawn_server,
            fast_qa_gate=fast_qa_gate, rag_embed=rag_embed,
        )
        if dry_run:
            continue
        sc = composite_qa_score(qa_out, aud_out if full_audit else None)
        rep = compute_coqa_repeat_rate(qa_out)
        print(f"[TIES-SWEEP] w=({wc:g},{wt:g}) composite_score={sc:.4f} coqa_repeat_any={rep:.4f}", flush=True)
        cands.append((sc, rep, wc, wt, cand_fp32, cand_t158, lbl))

    best_score = -1e9
    best_pair: Tuple[float, float] = weight_grid[0]
    best_fp32: Optional[Path] = None
    best_t158: Optional[Path] = None
    best_lbl = f"{int(round(best_pair[0] * 100))}_{int(round(best_pair[1] * 100))}"
    if cands:
        tie_eps = 0.02
        max_sc = max(c[0] for c in cands)
        in_band = [c for c in cands if (max_sc - c[0]) <= tie_eps]
        winner = min(in_band, key=lambda c: (c[1], -c[2], -c[0]))
        best_score, win_rep, wc_w, wt_w, best_fp32, best_t158, best_lbl = winner
        best_pair = (wc_w, wt_w)
        if len(in_band) > 1:
            print(
                f"[TIES-SWEEP] Tiebreak band (eps={tie_eps:.2f}, max={max_sc:.4f}): "
                f"{len(in_band)} candidates; picked w=({wc_w:g},{wt_w:g}) "
                f"(rep={win_rep:.4f}, score={best_score:.4f})",
                flush=True,
            )
        for c in cands:
            if c[6] != best_lbl:
                c[4].unlink(missing_ok=True)
                c[5].unlink(missing_ok=True)

    win_qa = eval_res_dir / f"{tag}_merged_qa.json"
    win_aud = eval_res_dir / f"{tag}_merged_audit.json"
    if not dry_run:
        print(f"[TIES-SWEEP] Selected weights={best_pair[0]:g},{best_pair[1]:g} (score={best_score:.4f})", flush=True)
    if not dry_run and best_fp32 is not None and best_fp32.exists() and best_t158 is not None and best_t158.exists():
        best_fp32.replace(merged_fp32)
        best_t158.replace(merged_t158)
        print(f"[TIES-SWEEP] Promoted winning checkpoints via rename -> {merged_fp32.name}, {merged_t158.name}", flush=True)
    else:
        run_cmd(
            f"ties_merge final (weights={best_pair[0]:g},{best_pair[1]:g})",
            [
                shale, "--ties-merge", fmt_win(str(merged_fp32)), fmt_win(str(anchor_fp32)),
                fmt_win(str(chat_fp32)), fmt_win(str(think_fp32)),
                "--weights", f"{best_pair[0]:g},{best_pair[1]:g}", "--density", str(density), "--scale", str(scale),
            ],
            repo, dry_run,
        )
        run_cmd(
            "ties_merge final quantize (t158, fp16-head)",
            [shale, "--quantize", fmt_win(str(merged_fp32)), fmt_win(str(merged_t158)), "t158", "--fp16-head"],
            repo, dry_run,
        )
    if not dry_run:
        src_qa = eval_res_dir / f"{tag}_merged_{best_lbl}_qa.json"
        src_aud = eval_res_dir / f"{tag}_merged_{best_lbl}_audit.json"
        if src_qa.exists():
            win_qa.write_text(src_qa.read_text(encoding="utf-8"), encoding="utf-8")
        if src_aud.exists():
            win_aud.write_text(src_aud.read_text(encoding="utf-8"), encoding="utf-8")
    return win_qa, win_aud


def select_best_candidate(
    merged_t158: Path,
    merged_qa: Path,
    merged_audit: Path,
    hybrid_t158: Path,
    hybrid_qa: Path,
    hybrid_audit: Path,
    dry_run: bool,
) -> Dict[str, Any]:
    """Compare merged vs. hybrid on composite QA+audit score and return winning paths."""
    if dry_run:
        print("[PROMOTE] (dry-run) will auto-compare merged vs. hybrid composite QA+audit score")
        return {"name": "merged_or_hybrid", "model": merged_t158, "qa": merged_qa, "audit": merged_audit}
    s_m = composite_qa_score(merged_qa, merged_audit if merged_audit.exists() else None)
    s_h = composite_qa_score(hybrid_qa, hybrid_audit if hybrid_audit.exists() else None)
    print(f"[PROMOTE] merged={s_m:.4f} vs hybrid={s_h:.4f}", flush=True)
    if s_h > s_m:
        print(f"[PROMOTE] Winner -> {hybrid_t158.name}", flush=True)
        return {"name": "hybrid", "model": hybrid_t158, "qa": hybrid_qa, "audit": hybrid_audit}
    print(f"[PROMOTE] Winner -> {merged_t158.name}", flush=True)
    return {"name": "merged", "model": merged_t158, "qa": merged_qa, "audit": merged_audit}


def run_rl_diff_audit(
    *,
    bpe: Path,
    eval_res_dir: Path,
    tag: str,
    repo: Path,
    dry_run: bool,
    run_cmd: Callable[[str, List[str], Path, bool], None],
    sft_fp32: Optional[Path] = None,
    chat_fp32: Optional[Path] = None,
    think_sft_fp32: Optional[Path] = None,
    think_fp32: Optional[Path] = None,
    orpo_data: Optional[Path] = None,
) -> None:
    """Run pure-stdlib CPU embedding weight-diff audit (arXiv:2612.45376) on RL branches."""
    if sft_fp32 and chat_fp32 and (dry_run or (sft_fp32.exists() and chat_fp32.exists())):
        cmd = [
            sys.executable, "scripts/eval/audit_rl_diff.py",
            "--pre", str(sft_fp32), "--post", str(chat_fp32), "--bpe", str(bpe),
            "--out", str(eval_res_dir / f"{tag}_branch_chat_rl_diff.json"),
        ]
        if orpo_data and (dry_run or orpo_data.exists()):
            cmd += ["--pairs", str(orpo_data), "--max-pairs", "500"]
        run_cmd("eval: rl-diff branch_chat (arXiv:2612.45376)", cmd, repo, dry_run)
    if think_sft_fp32 and think_fp32 and (dry_run or (think_sft_fp32.exists() and think_fp32.exists())):
        cmd = [
            sys.executable, "scripts/eval/audit_rl_diff.py",
            "--pre", str(think_sft_fp32), "--post", str(think_fp32), "--bpe", str(bpe),
            "--out", str(eval_res_dir / f"{tag}_branch_think_rl_diff.json"),
        ]
        run_cmd("eval: rl-diff branch_think (arXiv:2612.45376)", cmd, repo, dry_run)


def run_posttrain_extra_gates(
    *,
    shale: str,
    final_t158: Path,
    bpe: Path,
    data: Path,
    eval_res_dir: Path,
    tag: str,
    eval_backend: str,
    eval_kv: str,
    repo: Path,
    dry_run: bool,
    run_think_say: bool,
    run_niah4096: bool = False,
    run_niah8192: bool = False,
    use_srv: bool = True,
    rag_open: Optional[Path] = None,
    rag_embed: str = "",
    rag_k: int = 3,
    sft_fp32: Optional[Path] = None,
    chat_fp32: Optional[Path] = None,
    think_sft_fp32: Optional[Path] = None,
    think_fp32: Optional[Path] = None,
    orpo_data: Optional[Path] = None,
    run_cmd: Callable[[str, List[str], Path, bool], None],
) -> None:
    """Run post-training behavior audit, honesty/faithfulness, RL-diff, and long-context gates."""
    if rag_open is not None:
        aud_cmd = [
            sys.executable, "scripts/eval/audit_chat_behavior.py",
            "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
            "--rag", str(rag_open), "--rag-k", str(rag_k),
            "--eval-dir", str(data / "evals" / "qa"),
            "--backend", eval_backend, "--kv", eval_kv, "--allow-gpu",
            "--out", str(eval_res_dir / f"{tag}_final_audit.json"),
        ]
        if rag_embed:
            aud_cmd += ["--rag-embed", rag_embed]
        if use_srv:
            aud_cmd.append("--spawn-server")
        run_cmd("eval: final chat behavior audit", aud_cmd, repo, dry_run)
    run_rl_diff_audit(
        bpe=bpe, eval_res_dir=eval_res_dir, tag=tag, repo=repo, dry_run=dry_run, run_cmd=run_cmd,
        sft_fp32=sft_fp32, chat_fp32=chat_fp32, think_sft_fp32=think_sft_fp32,
        think_fp32=think_fp32, orpo_data=orpo_data,
    )
    arc_path = data / "evals" / "arc_easy_test_250.jsonl"
    if run_think_say and (arc_path.exists() or dry_run):
        ts_cmd = [
            sys.executable, "scripts/eval/audit_think_say_gap.py",
            "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
            "--data", str(arc_path), "--max-items", "50",
            "--backend", eval_backend, "--kv", eval_kv, "--allow-gpu",
            "--out", str(eval_res_dir / f"{tag}_final_think_say.json"),
        ]
        run_cmd("eval: think-say gap (arXiv:2612.42162)", ts_cmd, repo, dry_run)
    niah_path = data / "evals" / "tier2" / "niah_4096.jsonl"
    if run_niah4096 and (niah_path.exists() or dry_run):
        n_cmd = [
            sys.executable, "scripts/eval/run_tier2_eval.py",
            "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
            "--tier2-dir", str(data / "evals" / "tier2"), "--tasks", "niah4096",
            "--ctx", "4096", "--backend", eval_backend, "--kv", eval_kv,
            "--allow-gpu", "--chat-fmt",
            "--out", str(eval_res_dir / f"{tag}_final_niah4096.json"),
        ]
        if use_srv:
            n_cmd.append("--spawn-server")
        run_cmd("eval: niah4096 (4K context gate)", n_cmd, repo, dry_run)
    niah8k_path = data / "evals" / "tier2" / "niah_8192.jsonl"
    if run_niah8192 and (niah8k_path.exists() or dry_run):
        n8_cmd = [
            sys.executable, "scripts/eval/run_tier2_eval.py",
            "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
            "--tier2-dir", str(data / "evals" / "tier2"), "--tasks", "niah8192",
            "--ctx", "8192", "--backend", eval_backend, "--kv", eval_kv,
            "--allow-gpu", "--chat-fmt",
            "--out", str(eval_res_dir / f"{tag}_final_niah8192.json"),
        ]
        if use_srv:
            n8_cmd.append("--spawn-server")
        run_cmd("eval: niah8192 (8K context gate)", n8_cmd, repo, dry_run)
    gt_cmd = [
        sys.executable, "scripts/eval/run_generalist_eval.py",
        "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
        "--eval-dir", str(data / "evals"), "--rlvr-dir", str(data / "rlvr"),
        "--suite", "fast", "--tasks", "gsm8k,mbpp", "--think-mode", "--tokens", "640",
        "--backend", eval_backend, "--kv", eval_kv, "--chat-fmt",
        "--out", str(eval_res_dir / f"{tag}_final_gen_think.json"),
    ]
    if use_srv:
        gt_cmd.append("--spawn-server")
    run_cmd("eval: generalist think-mode (gsm8k,mbpp)", gt_cmd, repo, dry_run)
    mt_cmd = [
        sys.executable, "scripts/eval/run_tier2_eval.py",
        "--shale", shale, "--model", str(final_t158), "--bpe", str(bpe),
        "--tier2-dir", str(data / "evals" / "tier2"), "--tasks", "math500",
        "--think-mode", "--tokens", "640", "--backend", eval_backend, "--kv", eval_kv,
        "--allow-gpu", "--chat-fmt",
        "--out", str(eval_res_dir / f"{tag}_final_math500_think.json"),
    ]
    if use_srv:
        mt_cmd.append("--spawn-server")
    run_cmd("eval: tier2 think-mode (math500)", mt_cmd, repo, dry_run)


def build_branch_think_grpo_cmd(
    *,
    shale: str,
    think_sft_pfx: Path,
    bpe: Path,
    rlvr_dir: Path,
    grpo_dir: Path,
    abstain_rlvr: Path,
    hint_faith_rlvr: Path,
    hint_faith_frac: float,
    sft_data: Path,
    grpo_rounds: int,
    grpo_steps_per_round: int,
    pt_theta: str,
    crema_beta: float,
    fr_flag: List[str],
    fs_opsd: bool,
) -> List[str]:
    """Build the `run_rlvr_grpo.py` command for the parallel Think+RLVR branch."""
    cmd = [
        sys.executable, "scripts/rlvr/run_rlvr_grpo.py",
        "--shale", shale,
        "--model-init-fp32", f"{think_sft_pfx}_fp32.sil",
        "--model-rollout", f"{think_sft_pfx}_t158.sil",
        "--bpe", str(bpe),
        "--rlvr-dir", str(rlvr_dir),
        "--out-dir", str(grpo_dir),
        "--rounds", str(grpo_rounds),
        "--prompts-per-round", "64", "--group-size", "8",
        "--steps-per-round", str(grpo_steps_per_round),
        "--batch", "2", "--seq-len", "2048", "--grad-accum", "8", "--rope-theta", pt_theta,
        "--rollout-backend", "rdna3_burst", "--include-expanded",
        "--rag-frac", "0.16", "--rag-rlvr-file", str(abstain_rlvr),
        "--edit-repair-frac", "0.08", "--honeypot-frac", "0.10", "--claim-pair-frac", "0.06",
        "--hint-faith-frac", f"{hint_faith_frac:g}", "--hint-faith-file", str(hint_faith_rlvr),
        "--sft-anchor-file", str(sft_data), "--sft-anchor-count", "32",
        "--think-mode", "--think-len-target", "900", "--think-len-penalty", "0.15", "--rep-penalty", "0.25",
        "--tokens", "512", "--crema", "--crema-beta", str(crema_beta),
        "--lr", "1e-5", *fr_flag,
    ]
    if_path = rlvr_dir / "ifeval_constraints_rlvr.jsonl"
    if if_path.exists():
        cmd += ["--ifeval-frac", "0.10", "--ifeval-file", str(if_path)]
    if fs_opsd:
        cmd.append("--fs-opsd")
    return cmd
