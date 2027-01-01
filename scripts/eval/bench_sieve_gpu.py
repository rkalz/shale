#!/usr/bin/env python3
"""GPU benchmark harness for SIEVE (arXiv:2612.40324) over 4K-16K contexts.

Refuses to execute GPU runs without --allow-gpu; supports --dry-run on CPU.
Wraps `shale.exe --eval-sieve-ppl` and writes a JSON + Markdown summary.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

MODE_RE = re.compile(
    r"^\s*(dense|iso|sieve)\s*\|\s*nll=([0-9.]+)\s*\|\s*ppl=([0-9.]+)\s*\(([+-]?[0-9.]+)\)\s*\|\s*"
    r"niah=(\d+)/(\d+)\s*\|\s*([0-9.]+)\s*tok/s\s*\|\s*([0-9.]+)s",
    re.MULTILINE,
)


def _to_win_path(p: str) -> str:
    if p.startswith("/mnt/") and len(p) >= 7 and p[6] == "/":
        return f"{p[5].upper()}:\\" + p[7:].replace("/", "\\")
    return p


def parse_sieve_ppl_output(text: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for m in MODE_RE.finditer(text or ""):
        out[m.group(1)] = {
            "nll": float(m.group(2)),
            "ppl": float(m.group(3)),
            "ppl_delta": float(m.group(4)),
            "niah_ok": int(m.group(5)),
            "niah_tot": int(m.group(6)),
            "tok_s": float(m.group(7)),
            "elapsed_sec": float(m.group(8)),
        }
    return out


def build_commands(
    *,
    shale: str,
    model: str,
    bpe: str,
    corpus: str,
    contexts: List[int],
    budget_fracs: List[float],
    eval_tokens: int,
    windows: int,
    recent_win: int,
    imp_temp: float,
    dense_layers: int,
    backend: str,
) -> List[Dict[str, Any]]:
    is_win = shale.lower().endswith(".exe")
    m_arg = _to_win_path(model) if is_win else model
    b_arg = _to_win_path(bpe) if is_win else bpe
    c_arg = _to_win_path(corpus) if is_win else corpus
    jobs: List[Dict[str, Any]] = []
    for ctx in contexts:
        prefill = max(256, ctx - eval_tokens - 16)
        for frac in budget_fracs:
            budget = max(recent_win + 16, int(round(prefill * frac)))
            clusters = max(32, min(128, prefill // 16))
            cmd = [
                shale, "--eval-sieve-ppl", m_arg, b_arg, c_arg,
                "--backend", backend, "--ctx", str(ctx),
                "--prefill", str(prefill), "--eval-tokens", str(eval_tokens),
                "--windows", str(windows), "--budget", str(budget),
                "--recent", str(recent_win), "--clusters", str(clusters),
                "--imp-temp", f"{imp_temp:g}", "--dense-layers", str(dense_layers),
            ]
            jobs.append({
                "ctx": ctx, "prefill": prefill, "budget_frac": frac,
                "budget": budget, "clusters": clusters, "cmd": cmd,
            })
    return jobs


def format_markdown_table(results: List[Dict[str, Any]]) -> str:
    lines = [
        "| Ctx | Budget | Dense PPL | Iso PPL (Δ) | SIEVE PPL (Δ) | NIAH (D/I/S) | tok/s (D/S) |",
        "| ---: | :---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for r in results:
        m = r.get("metrics") or {}
        d, iso, sv = m.get("dense", {}), m.get("iso", {}), m.get("sieve", {})
        if not d:
            continue
        lines.append(
            f"| {r['ctx']} | {int(round(r['budget_frac'] * 100))}% ({r['budget']}) "
            f"| {d['ppl']:.3f} | {iso.get('ppl', 0):.3f} ({iso.get('ppl_delta', 0):+.3f}) "
            f"| {sv.get('ppl', 0):.3f} ({sv.get('ppl_delta', 0):+.3f}) "
            f"| {d['niah_ok']}/{iso.get('niah_ok', 0)}/{sv.get('niah_ok', 0)} of {d['niah_tot']} "
            f"| {d['tok_s']:.1f}/{sv.get('tok_s', 0):.1f} |"
        )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run SIEVE 4K-16K GPU PPL/NIAH sweep.")
    ap.add_argument("--shale", default="build/win/shale.exe")
    ap.add_argument("--model", default="/mnt/f/shale-data/models/shale_moe15b_v7_w17_merged_t158.sil")
    ap.add_argument("--bpe", default="/mnt/f/shale-data/v7/shale_32k_v7.silbpe")
    ap.add_argument("--corpus", default="/mnt/f/shale-data/v7/val_v7_balanced.txt")
    ap.add_argument("--contexts", default="4096,8192,16384")
    ap.add_argument("--budget-fracs", default="0.125,0.25")
    ap.add_argument("--eval-tokens", type=int, default=128)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--recent", type=int, default=32)
    ap.add_argument("--imp-temp", type=float, default=0.5)
    ap.add_argument("--dense-layers", type=int, default=1)
    ap.add_argument("--backend", default="rdna3_burst")
    ap.add_argument("--out", default="/mnt/f/shale-data/evals/results/sieve_gpu_4k_16k.json")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-gpu", action="store_true")
    args = ap.parse_args(argv)

    if not args.dry_run and not args.allow_gpu:
        print("Refusing to execute GPU sweep without --allow-gpu (use --dry-run to inspect).")
        return 2

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    fracs = [float(x.strip()) for x in args.budget_fracs.split(",") if x.strip()]
    jobs = build_commands(
        shale=args.shale, model=args.model, bpe=args.bpe, corpus=args.corpus,
        contexts=contexts, budget_fracs=fracs, eval_tokens=args.eval_tokens,
        windows=args.windows, recent_win=args.recent, imp_temp=args.imp_temp,
        dense_layers=args.dense_layers, backend=args.backend,
    )

    if args.dry_run:
        missing = [p for p in (args.shale, args.model, args.bpe, args.corpus) if not Path(p).exists()]
        print(f"[SIEVE-BENCH] dry_run=True | jobs={len(jobs)} | missing={missing}")
        for j in jobs:
            print("  $", " ".join(j["cmd"]))
        return 0 if not missing else 1

    t0 = time.time()
    results: List[Dict[str, Any]] = []
    for j in jobs:
        print(f"[SIEVE-BENCH] Running ctx={j['ctx']} frac={j['budget_frac']} budget={j['budget']}...", flush=True)
        proc = subprocess.run(j["cmd"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"SIEVE bench failed (rc={proc.returncode}):\n{proc.stdout}")
        metrics = parse_sieve_ppl_output(proc.stdout)
        results.append({**j, "metrics": metrics, "raw_tail": proc.stdout.strip().splitlines()[-4:]})
        print(proc.stdout.strip(), flush=True)

    table = format_markdown_table(results)
    print("\n" + table, flush=True)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps({"model": args.model, "backend": args.backend, "elapsed_sec": round(time.time() - t0, 2), "results": results, "markdown": table}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[SAVED] {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
