#!/usr/bin/env python3
"""Verifier-Filtered Rejection Sampling (RFT / STaR) for Shale.

100% anti-collapse safe: samples rollouts ONLY from our own Shale model on
training pools (gsm8k_train, mbpp_train, and optional expanded RLVR jsonls),
keeps only deterministically verified passing outputs via verifiers.py,
deduplicates passing completions per prompt (capped by --max-per-prompt),
and writes clean User:/Assistant: SFT blocks to warm up pass@k variance before GRPO.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifiers as V  # noqa: E402


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_completion(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def sanitize_block_part(s: str) -> str:
    return re.sub(r"\n{2,}", "\n", (s or "").replace("\r", "")).strip()


def _to_bin_path(path: Path, is_win_exe: bool) -> str:
    s = str(path.resolve())
    if is_win_exe and s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
        drive = s[5].upper()
        rest = s[7:].replace("/", "\\")
        return f"{drive}:\\{rest}"
    return s


def make_prompt(domain: str, item: Dict[str, Any]) -> str:
    if domain == "gsm8k" or domain == "math":
        return (
            "User: Solve this math problem step by step and end with '#### <number>'.\n\n"
            f"{item['question']}\nAssistant: "
        )
    hint = f"\nExample test: {item['test_list'][0]}" if item.get("test_list") else ""
    return (
        "User: Write a Python function to solve the following task. Return only valid Python code.\n\n"
        f"{item['prompt']}{hint}\nAssistant: "
    )


def generate_mock_rollouts(batch: List[Tuple[str, Dict[str, Any]]], n_samples: int) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for _domain, item in batch:
        domain = _domain
        comps: List[str] = []
        for k in range(n_samples):
            if domain in ("gsm8k", "math"):
                if k % 4 == 0:
                    comps.append(f"Step {k // 4 + 1}: compute carefully.\n#### {item['gold_number']}")
                elif k % 4 == 1:
                    # Intentional duplicate to verify deduplication
                    comps.append(f"Step 1: compute carefully.\n#### {item['gold_number']}")
                else:
                    comps.append("Let's guess randomly.\n#### -999999")
            else:
                if k % 4 == 0 and item.get("reference_code"):
                    comps.append(f"```python\n{item['reference_code']}\n```")
                elif k % 4 == 1 and item.get("reference_code"):
                    comps.append(f"```python\n# variant {k}\n{item['reference_code']}\n```")
                else:
                    comps.append("```python\npass\n```")
        out[str(item["id"])] = comps
    return out


def verify_one(domain: str, item: Dict[str, Any], comp: str) -> bool:
    if domain in ("gsm8k", "math"):
        _rew, _ext, ok = V.verify_gsm8k(comp, str(item["gold_number"]))
        return ok
    _rew, ok, _rsn = V.verify_python_mbpp(
        comp, item.get("test_imports", []), item.get("test_list", []), timeout_sec=3.0
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shale", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--bpe", required=True)
    ap.add_argument("--rlvr-dir", default=r"F:\shale-data\rlvr")
    ap.add_argument("--out", default=r"F:\shale-data\rlvr\rft_star_sft.txt")
    ap.add_argument("--out-stats", default="")
    ap.add_argument("--backend", default="rdna3_burst")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-prompts", type=int, default=256)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--max-per-prompt", type=int, default=3)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=768)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--domains", choices=["all", "math", "python"], default="all",
                    help="Restrict prompt pool to math, python, or all")
    ap.add_argument("--balance-domains", action="store_true",
                    help="Use a 50/50 split between math and python when --domains all")
    ap.add_argument("--include-expanded", action="store_true",
                    help="Also include python_rlvr_expanded.jsonl and math_rlvr_expanded.jsonl when present")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not args.dry_run and not args.model:
        raise RuntimeError("--model is required when not using --dry-run")

    rlvr_dir = Path(args.rlvr_dir)
    math_pool: List[Tuple[str, Dict[str, Any]]] = []
    py_pool: List[Tuple[str, Dict[str, Any]]] = []
    if args.domains in ("all", "math"):
        for r in load_jsonl(rlvr_dir / "gsm8k_train.jsonl"):
            if r.get("question") and r.get("gold_number") is not None:
                math_pool.append(("gsm8k", r))
        if args.include_expanded:
            for r in load_jsonl(rlvr_dir / "math_rlvr_expanded.jsonl"):
                if r.get("question") and r.get("gold_number") is not None:
                    math_pool.append(("math", r))
    if args.domains in ("all", "python"):
        for r in load_jsonl(rlvr_dir / "mbpp_train.jsonl"):
            if r.get("prompt") and r.get("test_list"):
                py_pool.append(("mbpp", r))
        if args.include_expanded:
            for r in load_jsonl(rlvr_dir / "python_rlvr_expanded.jsonl"):
                if r.get("prompt") and r.get("test_list"):
                    py_pool.append(("mbpp", r))

    rng = random.Random(args.seed)
    rng.shuffle(math_pool)
    rng.shuffle(py_pool)

    if args.domains == "math":
        pool = math_pool
        batch = pool[: args.max_prompts] if args.max_prompts > 0 else pool
    elif args.domains == "python":
        pool = py_pool
        batch = pool[: args.max_prompts] if args.max_prompts > 0 else pool
    elif args.balance_domains and args.max_prompts > 0:
        half = args.max_prompts // 2
        m_take = min(half, len(math_pool))
        p_take = min(args.max_prompts - m_take, len(py_pool))
        if m_take + p_take < args.max_prompts:
            m_take = min(args.max_prompts - p_take, len(math_pool))
        batch = math_pool[:m_take] + py_pool[:p_take]
        rng.shuffle(batch)
        pool = math_pool + py_pool
    else:
        pool = math_pool + py_pool
        rng.shuffle(pool)
        batch = pool[: args.max_prompts] if args.max_prompts > 0 else pool

    if not pool:
        raise RuntimeError(f"No RLVR prompts found under {rlvr_dir} for domains={args.domains}")

    by_id = {str(item["id"]): (domain, item) for domain, item in batch}
    is_win_exe = args.shale.lower().endswith(".exe")

    if args.dry_run:
        rollouts = generate_mock_rollouts(batch, args.n_samples)
    else:
        out_parent = Path(args.out).resolve().parent
        out_parent.mkdir(parents=True, exist_ok=True)
        td_path = out_parent / f"_tmp_rft_{args.domains}_{args.seed}" if is_win_exe else Path(tempfile.mkdtemp(prefix="shale_rft_"))
        td_path.mkdir(parents=True, exist_ok=True)
        try:
            in_tsv = td_path / "prompts.tsv"
            out_tsv = td_path / "rollouts.tsv"
            with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
                for domain, item in batch:
                    f.write(f"{item['id']}\t{V.escape_tsv(make_prompt(domain, item))}\n")
            cmd = [
                args.shale, "--gen-batch",
                _to_bin_path(Path(args.model), is_win_exe),
                _to_bin_path(Path(args.bpe), is_win_exe),
                _to_bin_path(in_tsv, is_win_exe),
                _to_bin_path(out_tsv, is_win_exe),
                "--backend", args.backend, "--threads", str(args.threads),
                "--tokens", str(args.tokens), "--ctx", str(args.ctx),
                "--n-samples", str(args.n_samples),
                "--temp", str(args.temp), "--top-p", str(args.top_p), "--min-p", str(args.min_p),
                "--seed", str(args.seed), "--stop", "\\nUser:",
            ]
            repo_cwd = "/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale" if is_win_exe and Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale").exists() else None
            rc = subprocess.run(cmd, cwd=repo_cwd, check=False).returncode
            if rc != 0:
                raise RuntimeError(f"RFT --gen-batch failed (rc={rc})")
            rollouts = {}
            with out_tsv.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 4:
                        rollouts.setdefault(parts[0], []).append(V.unescape_tsv(parts[3]))
        finally:
            shutil.rmtree(td_path, ignore_errors=True)

    def _grade_prompt(item_id: str) -> Tuple[str, List[str], int, int]:
        domain, item = by_id[item_id]
        comps = rollouts.get(item_id, [])
        seen: set[str] = set()
        kept: List[str] = []
        n_pass = 0
        for comp in comps:
            c = comp.strip()
            if not c:
                continue
            if verify_one(domain, item, c):
                n_pass += 1
                key = normalize_completion(c)
                if key not in seen and len(kept) < args.max_per_prompt:
                    seen.add(key)
                    kept.append(c)
        return item_id, kept, n_pass, len(comps)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_grade_prompt, list(by_id.keys())))

    sft_blocks: List[str] = []
    prompts_solved = 0
    total_pass = 0
    total_rollouts = 0
    kept_total = 0
    domain_counts: Dict[str, int] = {}

    for item_id, kept, n_pass, n_tot in results:
        domain, item = by_id[item_id]
        total_pass += n_pass
        total_rollouts += n_tot
        if kept:
            prompts_solved += 1
            prompt = sanitize_block_part(make_prompt(domain, item))
            for comp in kept:
                clean_comp = sanitize_block_part(comp)
                if not clean_comp:
                    continue
                sft_blocks.append(f"{prompt} {clean_comp}")
                kept_total += 1
                domain_counts[domain] = domain_counts.get(domain, 0) + 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if sft_blocks:
        out_path.write_text("\n\n".join(sft_blocks) + "\n\n", encoding="utf-8")
    else:
        out_path.write_text("", encoding="utf-8")

    stats = {
        "dry_run": bool(args.dry_run),
        "prompts": len(batch),
        "n_samples": args.n_samples,
        "max_per_prompt": args.max_per_prompt,
        "total_rollouts": total_rollouts,
        "total_pass": total_pass,
        "prompts_solved": prompts_solved,
        "pass_at_n": (prompts_solved / len(batch)) if batch else 0.0,
        "kept_sft_examples": kept_total,
        "domain_counts": domain_counts,
        "out": str(out_path),
    }
    if args.out_stats:
        sp = Path(args.out_stats)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(
        f"[RFT-STAR] dry_run={args.dry_run} prompts={len(batch)} solved={prompts_solved} "
        f"({100.0 * stats['pass_at_n']:.1f}%) pass={total_pass}/{total_rollouts} "
        f"kept_dedup={kept_total} domains={domain_counts} -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
