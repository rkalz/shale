#!/usr/bin/env python3
"""Self-review diagnostic generator for Shale.

Reads:
  - moe_inspect_latest.json   (per-domain BPB, dead/zombie experts, knockouts, entropy)
  - eval JSONs                (generalist + Tier-2 benchmark scores & raw-vs-norm gaps)
  - training log              (loss/val curve, tok/s throughput, moe_load recovery)
  - rag_shale_docs.txt        (optional architecture/design excerpts)

Outputs a structured Markdown Next-Run Proposal. Defaults to deterministic
--digest-only (zero GPU touch). Optionally invokes CPU Shale (--backend avx2_vnni)
to draft narrative commentary when --shale/--model/--bpe are provided.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GPU_BACKENDS = {"rdna3", "rdna3_burst", "vulkan", "d3d12", "gpu", "gt740m", "mega", "hd4000", "hd4000_mega"}


def analyze_moe_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    cats = data.get("categories", [])
    layers = data.get("layers", [])

    cats_sorted = sorted(cats, key=lambda c: float(c.get("bpb", 0.0)), reverse=True)
    cat_names = [c.get("name", f"cat_{i}") for i, c in enumerate(cats)]

    dead: List[Dict[str, Any]] = []
    watchlist: List[Dict[str, Any]] = []
    neg_ko: List[Dict[str, Any]] = []
    layer_entropy: List[Tuple[int, float]] = []

    for lyr in layers:
        li = int(lyr.get("layer", -1))
        ent = float(lyr.get("entropy", 0.0))
        layer_entropy.append((li, ent))
        for ex in lyr.get("experts", []):
            ei = int(ex.get("e", -1))
            act = float(ex.get("act_pct", 0.0))
            ramp = float(ex.get("ramp", 0.0))
            pct = float(ex.get("pct", 0.0))
            ko = float(ex.get("ko_dloss", 0.0))
            by_cat_ko = ex.get("by_cat_ko") or []
            top_toks = ex.get("top_tokens") or []

            if act < 4.0 and ramp < 0.35:
                dead.append({
                    "layer": li, "expert": ei, "pct": pct, "act_pct": act,
                    "ramp": ramp, "ko_dloss": ko, "top_tokens": top_toks[:5],
                })
            elif act < 10.0:
                watchlist.append({
                    "layer": li, "expert": ei, "pct": pct, "act_pct": act,
                    "ramp": ramp, "ko_dloss": ko, "top_tokens": top_toks[:5],
                })

            if ko < -0.005:
                best_pos = (0.0, "")
                worst_neg = (0.0, "")
                for ci, val in enumerate(by_cat_ko):
                    fv = float(val)
                    cn = cat_names[ci] if ci < len(cat_names) else f"cat_{ci}"
                    if fv > best_pos[0]:
                        best_pos = (fv, cn)
                    if fv < worst_neg[0]:
                        worst_neg = (fv, cn)
                neg_ko.append({
                    "layer": li, "expert": ei, "act_pct": act, "ramp": ramp,
                    "ko_dloss": ko,
                    "best_cat": best_pos[1], "best_cat_ko": best_pos[0],
                    "worst_cat": worst_neg[1], "worst_cat_ko": worst_neg[0],
                })

    dead.sort(key=lambda x: (x["act_pct"], x["ramp"]))
    neg_ko.sort(key=lambda x: x["ko_dloss"])
    return {
        "model": data.get("model", ""),
        "n_layers": data.get("n_layers", len(layers)),
        "n_experts": data.get("n_experts", 0),
        "top_k": data.get("top_k", 0),
        "ideal_load_pct": data.get("ideal_load_pct", 0.0),
        "has_knockout": bool(data.get("has_knockout", False)),
        "cats_sorted": cats_sorted,
        "dead": dead,
        "watchlist": watchlist,
        "neg_ko": neg_ko,
        "layer_entropy": layer_entropy,
        "redundant_pairs": sum(len(l.get("redundant_pairs", [])) for l in layers),
    }


def analyze_train_log(path: Path) -> Dict[str, Any]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    step_re = re.compile(
        r"step\s+(\d+)/(\d+)\s*\|\s*loss=([0-9.eE+\-]+)"
        r"(?:\s*\|\s*mtp=([0-9.eE+\-]+))?"
        r"(?:\s*\|\s*moe_load=([0-9.]+)\.\.([0-9.]+)%)?"
        r".*?lr=([0-9.eE+\-]+).*?([0-9.]+)\s*tok/s"
    )
    val_re = re.compile(r"(?:step\s+(\d+)|EVAL).*?val_loss=([0-9.]+)")
    steps: List[Dict[str, Any]] = []
    vals: List[Tuple[int, float]] = []
    for ln in txt.splitlines():
        m = step_re.search(ln)
        if m:
            steps.append({
                "step": int(m.group(1)),
                "total": int(m.group(2)),
                "loss": float(m.group(3)),
                "mtp": float(m.group(4)) if m.group(4) else None,
                "moe_min": float(m.group(5)) if m.group(5) else None,
                "moe_max": float(m.group(6)) if m.group(6) else None,
                "lr": float(m.group(7)),
                "tok_s": float(m.group(8)),
            })
        mv = val_re.search(ln)
        if mv:
            vals.append((int(mv.group(1) or 0), float(mv.group(2))))

    tok_rates = [s["tok_s"] for s in steps]
    return {
        "path": str(path),
        "n_logged_steps": len(steps),
        "first": steps[0] if steps else None,
        "latest": steps[-1] if steps else None,
        "median_tok_s": statistics.median(tok_rates) if tok_rates else 0.0,
        "min_tok_s": min(tok_rates) if tok_rates else 0.0,
        "max_tok_s": max(tok_rates) if tok_rates else 0.0,
        "has_nan": any(s["loss"] != s["loss"] for s in steps),
        "vals": vals,
    }


def analyze_eval_jsons(paths: List[Path]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in paths:
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        model = data.get("model", p.stem)
        few_shot = bool(data.get("few_shot", False))
        for tname, tr in data.get("tasks", {}).items():
            if tr.get("dry_run"):
                continue
            if tr.get("type") == "mc":
                raw = 100.0 * float(tr.get("acc_raw", 0.0))
                norm = 100.0 * float(tr.get("acc_norm", 0.0))
                rows.append({
                    "source": p.name, "model": Path(model).name, "task": tname,
                    "type": "mc", "n": int(tr.get("n", 0)),
                    "primary": f"{norm:.2f}% norm", "detail": f"{raw:.2f}% raw (gap={raw - norm:+.1f}pp)",
                    "raw_norm_gap": raw - norm, "elapsed_sec": float(tr.get("elapsed_sec", 0.0)),
                    "few_shot": few_shot,
                })
            else:
                acc = 100.0 * float(tr.get("acc", 0.0))
                ok = int(tr.get("ok", 0))
                n = int(tr.get("n", 0))
                extra = f"{ok}/{n}"
                if "inst_acc" in tr:
                    extra += f" | inst={100.0 * float(tr['inst_acc']):.2f}%"
                rows.append({
                    "source": p.name, "model": Path(model).name, "task": tname,
                    "type": "gen", "n": n,
                    "primary": f"{acc:.2f}%", "detail": extra,
                    "raw_norm_gap": 0.0, "elapsed_sec": float(tr.get("elapsed_sec", 0.0)),
                    "few_shot": few_shot,
                })
    return rows


CORE_SHALE_IDS = {
    "2402.17764", "2408.15664", "2412.19437", "2505.16932", "2507.17634",
    "2508.01483", "2405.18392", "2501.00656", "2503.14476", "2503.20783",
    "2404.07965", "2411.09009", "2603.15031",
}


def extract_rag_excerpts(
    paths: List[Path],
    keywords: List[str],
    max_items: int = 6,
) -> Tuple[List[str], List[str], List[str]]:
    """Split excerpts into (5A: Shale docs/codebase, 5B: fresh 2026 arXiv papers, 5C: frontier lab blogs)."""
    base_scored: List[Tuple[int, str]] = []
    fresh_scored: List[Tuple[int, str]] = []
    blog_scored: List[Tuple[int, str]] = []
    for path in paths:
        if not path.exists():
            continue
        blocks = [b.strip() for b in path.read_text(encoding="utf-8", errors="ignore").split("\n\n") if len(b.strip()) >= 40]
        local_base: List[Tuple[int, str]] = []
        local_fresh: List[Tuple[int, str]] = []
        local_blog: List[Tuple[int, str]] = []
        for b in blocks:
            bl = b.lower()
            sc = sum(1 for k in keywords if k in bl)
            if sc <= 0:
                continue
            snippet = b.replace("\n", " ")[:320]
            if b.startswith("[LLM-Research-2026"):
                m = re.search(r"arXiv:([0-9]+\.[0-9]+)", b)
                if m and m.group(1) in CORE_SHALE_IDS:
                    continue
                local_fresh.append((sc, snippet))
            elif b.startswith("[Frontier-Blog "):
                local_blog.append((sc, snippet))
            else:
                local_base.append((sc, snippet))
        local_base.sort(key=lambda x: x[0], reverse=True)
        local_fresh.sort(key=lambda x: x[0], reverse=True)
        local_blog.sort(key=lambda x: x[0], reverse=True)
        per_src = max(2, max_items // max(1, len(paths)))
        base_scored.extend(local_base[:per_src])
        fresh_scored.extend(local_fresh[:max_items])
        blog_scored.extend(local_blog[:max_items])
    base_scored.sort(key=lambda x: x[0], reverse=True)
    fresh_scored.sort(key=lambda x: x[0], reverse=True)
    blog_scored.sort(key=lambda x: x[0], reverse=True)
    # Deduplicate by prefix
    def _dedup(items: List[Tuple[int, str]], cap: int) -> List[str]:
        out: List[str] = []
        seen = set()
        for _, txt in items:
            key = txt[:80].lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(txt)
            if len(out) >= cap:
                break
        return out
    return _dedup(base_scored, max_items), _dedup(fresh_scored, max_items), _dedup(blog_scored, max_items)


def render_proposal_md(
    moe: Optional[Dict[str, Any]],
    tlog: Optional[Dict[str, Any]],
    eval_rows: List[Dict[str, Any]],
    excerpts_base: List[str],
    excerpts_2026: List[str],
    excerpts_blogs: Optional[List[str]] = None,
    narrative: str = "",
) -> str:
    lines: List[str] = []
    lines.append(f"# Shale Self-Review & Next-Run Proposal")
    lines.append(f"_Generated {time.strftime('%Y-%m-%d %H:%M:%S')} (deterministic CPU diagnostic)_")
    lines.append("")

    # 1. Training Health
    if tlog and tlog.get("latest"):
        f0 = tlog["first"]
        fl = tlog["latest"]
        lines.append("## 1. Training Log Health")
        lines.append(f"- **Log:** `{tlog['path']}` ({tlog['n_logged_steps']} logged step lines)")
        lines.append(f"- **Progress:** step `{fl['step']}/{fl['total']}` | LR `{fl['lr']}` | NaN detected: `{tlog['has_nan']}`")
        lines.append(f"- **Loss trajectory:** `{f0['loss']:.4f}` (step {f0['step']}) → `{fl['loss']:.4f}` (step {fl['step']})")
        if fl.get("moe_min") is not None:
            lines.append(f"- **MoE load range:** `{f0['moe_min']:.1f}%..{f0['moe_max']:.1f}%` → `{fl['moe_min']:.1f}%..{fl['moe_max']:.1f}%`")
        lines.append(f"- **Throughput:** median `{tlog['median_tok_s']:,.1f} tok/s` (min `{tlog['min_tok_s']:,.1f}`, max `{tlog['max_tok_s']:,.1f}`)")
        if tlog["vals"]:
            last_vs = ", ".join(f"s{st}={vl:.4f}" for st, vl in tlog["vals"][-5:])
            lines.append(f"- **Recent val_loss:** {last_vs}")
        lines.append("")

    # 2. Eval Scorecard
    if eval_rows:
        lines.append("## 2. Benchmark Scorecard & Length-Bias Diagnostics")
        lines.append("| Task | N | Primary | Detail | Time |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in eval_rows:
            lines.append(f"| `{r['task']}` | {r['n']} | {r['primary']} | {r['detail']} | {r['elapsed_sec']:.1f}s |")
        gaps = [r for r in eval_rows if r["type"] == "mc" and abs(r["raw_norm_gap"]) >= 8.0]
        if gaps:
            lines.append("")
            lines.append("**Length-Bias Findings:**")
            for g in gaps:
                lines.append(f"- `{g['task']}` raw-vs-norm gap is **{g['raw_norm_gap']:+.1f} pp** — high raw > norm suggests common/short token calibration bias (consider relaxing `--rho-keep` → `0.85–1.0` and annealing in Stage 3).")
        lines.append("")

    # 3. MoE Expert Health & Domain BPB
    if moe:
        lines.append("## 3. MoE Expert Health & Per-Domain BPB")
        lines.append(f"- **Model:** `{Path(moe['model']).name}` | L={moe['n_layers']} E={moe['n_experts']} top-{moe['top_k']} | ideal={moe['ideal_load_pct']:.2f}% | redundant pairs={moe['redundant_pairs']}")
        ents = [e for _, e in moe["layer_entropy"]]
        if ents:
            lo_l = min(moe["layer_entropy"], key=lambda x: x[1])
            hi_l = max(moe["layer_entropy"], key=lambda x: x[1])
            lines.append(f"- **Routing entropy:** `{lo_l[1]:.2f}` (L{lo_l[0]}) to `{hi_l[1]:.2f}` (L{hi_l[0]})")
        lines.append(f"- **Dead / zombie experts (`act<4%, ramp<0.35`):** **{len(moe['dead'])}**")
        if moe["dead"]:
            d_str = ", ".join(f"L{d['layer']}:E{d['expert']:02d} (act={d['act_pct']:.1f}%, ramp={d['ramp']:.3f})" for d in moe["dead"])
            lines.append(f"  - {d_str}")
        if moe["watchlist"]:
            w_str = ", ".join(f"L{w['layer']}:E{w['expert']:02d} ({w['act_pct']:.1f}%)" for w in moe["watchlist"][:10])
            lines.append(f"- **Low-activity watchlist (`act<10%`):** {len(moe['watchlist'])} ({w_str})")
        lines.append(f"- **Negative-KO experts (`ko_dloss<-0.005`):** **{len(moe['neg_ko'])}**")
        for nk in moe["neg_ko"][:8]:
            kind = "noise/mismatch (helps home domain)" if nk["best_cat_ko"] > 0.005 else "net-negative candidate"
            lines.append(f"  - `L{nk['layer']}:E{nk['expert']:02d}` ko=`{nk['ko_dloss']:+.4f}` | best=`{nk['best_cat']}` ({nk['best_cat_ko']:+.3f}) | worst=`{nk['worst_cat']}` ({nk['worst_cat_ko']:+.3f}) → *{kind}*")
        lines.append("")
        lines.append("### Per-Domain BPB Ranking (Highest → Lowest)")
        lines.append("| Domain | BPB | PPL | Recommended Mix Action |")
        lines.append("|---|---:|---:|---|")
        for c in moe["cats_sorted"]:
            bpb = float(c.get("bpb", 0.0))
            ppl = float(c.get("ppl", 0.0))
            if bpb >= 1.15:
                act = "**UPWEIGHT** (starved)"
            elif bpb <= 0.82:
                act = "Slightly trim (thriving)"
            else:
                act = "Hold steady"
            lines.append(f"| `{c['name']}` | {bpb:.3f} | {ppl:.2f} | {act} |")
        lines.append("")

    # 4. Actionable Next-Run Proposal
    lines.append("## 4. Recommended Next-Run Knobs")
    recs: List[str] = []
    if moe and moe["dead"]:
        spec = ",".join(f"{d['layer']}:{d['expert']}" for d in moe["dead"])
        recs.append(f"**Re-seed dead early experts before next stage:** `--reseed-moe {spec}` (reclaims `{100.0 * len(moe['dead']) / max(1, (moe['n_layers'] - 1) * max(1, moe['n_experts'])):.2f}%` routed FFN capacity).")
    if moe and moe["cats_sorted"]:
        top_starved = [c["name"] for c in moe["cats_sorted"][:5] if float(c.get("bpb", 0.0)) >= 1.10]
        if top_starved:
            recs.append(f"**Rebalance data mix toward starved domains:** {', '.join(f'`{x}`' for x in top_starved)}.")
    if moe and moe["neg_ko"]:
        recs.append("**Annealing router stability:** Keep aux-loss-free bias active on plateau, then freeze router bias (`--lr-sched sqrt_decay`, `gamma -> 0`) + apply WSM/WSD-SWA (`--avg-sil`) over the last 3–5 checkpoints to remove negative-KO mismatch noise.")
    if any(r["type"] == "mc" and r["raw_norm_gap"] >= 8.0 for r in eval_rows):
        recs.append("**Reduce Rho-1 high-loss/stopword bias:** raise `--rho-keep 0.70 -> 0.85 --rho-drop-top 0.05` on plateau, relax to `1.0` during Stage 3 cooldown.")
    if any(r["task"] in ("gsm8k", "math500", "mbpp", "mbpp_plus", "humaneval_plus") and r["primary"].startswith(("0.", "1.", "2.", "3.")) for r in eval_rows):
        recs.append("**Unlock post-training math/code headroom:** run `SFT v3 -> RFT/STaR rejection sampling -> ORPO -> Dr. GRPO` on the expanded 2,838 Python + 7,496 MATH RLVR pools (and pair inference with `<python>` REPL tool calls).")
    if tlog and tlog["median_tok_s"] > 0 and tlog["median_tok_s"] < 12000:
        recs.append(f"**Throughput check:** median `{tlog['median_tok_s']:,.1f} tok/s` is below target `12,200 tok/s`; verify `--sac-full 2` and inspect background GPU contention.")
    if not recs:
        recs.append("No critical regressions detected — proceed with planned Stage 3 annealing and post-training pipeline.")
    for i, r in enumerate(recs, 1):
        lines.append(f"{i}. {r}")
    lines.append("")

    # 5A. Grounded Shale Docs & Codebase Context
    if excerpts_base or excerpts_2026 or excerpts_blogs:
        lines.append("## 5. Grounded Context & Fresh 2026 Research")
    if excerpts_base:
        lines.append("### 5A. Shale Docs, Codebase & Implemented Recipes")
        for ex in excerpts_base:
            lines.append(f"- {ex}")
        lines.append("")
    if excerpts_2026:
        lines.append("### 5B. Fresh 2026 Research Candidates (Not Yet Implemented)")
        for ex in excerpts_2026:
            lines.append(f"- {ex}")
        lines.append("")
    if excerpts_blogs:
        lines.append("### 5C. Frontier Lab & ML-Systems Blog Excerpts")
        for ex in excerpts_blogs:
            lines.append(f"- {ex}")
        lines.append("")

    if narrative:
        lines.append("## 6. CPU Shale Narrative Commentary")
        lines.append(narrative.strip())
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def maybe_run_cpu_shale(args: argparse.Namespace, digest_md: str) -> str:
    if args.digest_only or not (args.shale and args.model and args.bpe):
        return ""
    if not args.allow_gpu and args.backend.lower() in GPU_BACKENDS:
        raise SystemExit(f"Refusing GPU backend '{args.backend}' without --allow-gpu")
    prompt = (
        "Based on the diagnostic report below, summarize the top 3 actionable improvements "
        "for the next Shale training run in concise bullet points.\n\n"
        f"{digest_md[:3200]}\n\nTop 3 next-run actions:\n-"
    )
    with tempfile.TemporaryDirectory(prefix="shale_rev_") as td:
        in_tsv = Path(td) / "in.tsv"
        out_tsv = Path(td) / "out.tsv"
        esc = prompt.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")
        in_tsv.write_text(f"rev0\t{esc}\n", encoding="utf-8")
        cmd = [
            args.shale, "--gen-batch", args.model, args.bpe, str(in_tsv), str(out_tsv),
            "--backend", args.backend, "--threads", str(args.threads),
            "--tokens", "180", "--n-samples", "1", "--temp", "0.0", "--ctx", "2048",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if proc.returncode != 0:
            return f"_(CPU Shale invocation failed rc={proc.returncode})_"
        lines = out_tsv.read_text(encoding="utf-8").splitlines()
        if not lines:
            return ""
        parts = lines[0].split("\t")
        if len(parts) < 4:
            return ""
        raw = parts[3].replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
        return "-" + raw


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate structured Next-Run Proposal from Shale diagnostics")
    ap.add_argument("--moe-json", default="")
    ap.add_argument("--eval-json", action="append", default=[])
    ap.add_argument("--train-log", default="")
    ap.add_argument("--rag-docs", action="append", default=[], help="RAG .txt file(s); repeatable or comma-separated")
    ap.add_argument("--out", default="")
    ap.add_argument("--digest-only", action="store_true", default=True)
    ap.add_argument("--with-model", action="store_true", help="Invoke CPU Shale for narrative commentary")
    ap.add_argument("--shale", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--bpe", default="")
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    if args.with_model:
        args.digest_only = False

    moe = analyze_moe_json(Path(args.moe_json)) if args.moe_json and Path(args.moe_json).exists() else None
    tlog = analyze_train_log(Path(args.train_log)) if args.train_log and Path(args.train_log).exists() else None
    eval_rows = analyze_eval_jsons([Path(p) for p in args.eval_json])
    # Dynamically emphasize keywords matching observed bottlenecks
    kws = ["moe", "reseed", "anneal", "sqrt_decay", "rho", "wsm", "swa", "normuon", "grpo", "sac", "ternary", "quantization"]
    if moe and moe.get("dead"):
        kws += ["expert pruning", "expert merging", "expert splitting", "dead expert", "routing", "skip expert"]
    if moe and moe.get("neg_ko"):
        kws += ["load balancing", "router", "specialization"]
    if any(r["type"] == "mc" and r["raw_norm_gap"] >= 8.0 for r in eval_rows):
        kws += ["length bias", "calibration", "token selection"]
    if any(r["task"] in ("gsm8k", "math500", "mbpp", "mbpp_plus", "humaneval_plus") for r in eval_rows):
        kws += ["rlvr", "reasoning", "verifiable", "tool"]
    if tlog and tlog.get("median_tok_s", 0) < 12000:
        kws += ["kernel", "memory bandwidth", "throughput", "flashattention"]
    rag_paths: List[Path] = []
    for spec in args.rag_docs:
        for part in spec.split(","):
            part = part.strip()
            if part:
                rag_paths.append(Path(part))
    ex_base, ex_2026, ex_blogs = extract_rag_excerpts(rag_paths, kws, max_items=6) if rag_paths else ([], [], [])

    md = render_proposal_md(moe, tlog, eval_rows, ex_base, ex_2026, ex_blogs)
    narrative = maybe_run_cpu_shale(args, md)
    if narrative:
        md = render_proposal_md(moe, tlog, eval_rows, ex_base, ex_2026, ex_blogs, narrative=narrative)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
        print(f"[SAVED] {out_p} ({len(md)} bytes)")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
