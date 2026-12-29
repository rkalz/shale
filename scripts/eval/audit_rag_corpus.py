#!/usr/bin/env python3
"""Scan rag_*.txt packs for systemic corpus hygiene defects (stdlib-only).

Measures per-pack and overall rates of unstripped wikitext templates, media/table
syntax, HTML tags/entities, forum meta-chatter, tiny stubs, oversized cards, and
missing [Source | Title] bracket headers.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

DEFECT_RES = {
    "raw_wikitext_template": re.compile(r"\{\{|\}\}|Infobox\s+\w+|cite\s+(?:web|news|book|journal)", re.IGNORECASE),
    "raw_wiki_media_table": re.compile(r"thumb\||\bFile:|\bImage:|\{\||\|-\s|\|\||''", re.IGNORECASE),
    "raw_html_entities": re.compile(r"<(?:ref|div|span|br|table|tr|td)\b|&(?:nbsp|amp|lt|gt|quot);", re.IGNORECASE),
    "forum_meta_chatter": re.compile(
        r"(?:don't have the reputation|enough reputation|marked as duplicate|"
        r"\bupvote\b|\bdownvote\b|accepted answer|closed as off-topic)",
        re.IGNORECASE,
    ),
}


def split_passages(raw_text: str) -> List[str]:
    if "<|endoftext|>" in raw_text:
        parts = raw_text.split("<|endoftext|>")
    elif "\n\n" in raw_text:
        parts = re.split(r"\n{2,}", raw_text)
    else:
        parts = raw_text.splitlines()
    return [p.strip() for p in parts if p.strip()]


def audit_pack(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    passages = split_passages(text)
    n = len(passages)
    counts: Dict[str, int] = {k: 0 for k in DEFECT_RES}
    counts["too_short_stub"] = 0
    counts["oversized_over_768"] = 0
    counts["missing_bracket_header"] = 0
    samples: Dict[str, List[str]] = {k: [] for k in counts}

    for p in passages:
        plen = len(p)
        snip = p[:160].replace("\n", " ")
        for name, rx in DEFECT_RES.items():
            if rx.search(p):
                counts[name] += 1
                if len(samples[name]) < 3:
                    samples[name].append(snip)
        if plen < 80:
            counts["too_short_stub"] += 1
            if len(samples["too_short_stub"]) < 3:
                samples["too_short_stub"].append(snip)
        if plen > 768:
            counts["oversized_over_768"] += 1
            if len(samples["oversized_over_768"]) < 3:
                samples["oversized_over_768"].append(snip)
        if not p.startswith("["):
            counts["missing_bracket_header"] += 1
            if len(samples["missing_bracket_header"]) < 3:
                samples["missing_bracket_header"].append(snip)

    rates = {k: round((v / n) if n else 0.0, 5) for k, v in counts.items()}
    return {
        "file": path.name,
        "passages": n,
        "bytes": path.stat().st_size,
        "counts": counts,
        "rates": rates,
        "samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit rag_*.txt packs for hygiene defects.")
    ap.add_argument("--data-dir", default="/mnt/f/shale-data")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    has_w26 = (data_dir / "rag_wiki_2026.txt").exists()
    pack_paths = []
    for p in sorted(data_dir.glob("rag_*.txt")):
        if p.name == "rag_shale_codebase.txt":
            continue
        if has_w26 and p.name == "rag_wiki.txt":
            continue
        pack_paths.append(p)

    pack_reports = [audit_pack(p) for p in pack_paths]
    total_docs = sum(r["passages"] for r in pack_reports)
    totals: Dict[str, int] = {}
    for r in pack_reports:
        for k, v in r["counts"].items():
            totals[k] = totals.get(k, 0) + v
    total_rates = {k: round((v / total_docs) if total_docs else 0.0, 5) for k, v in totals.items()}

    print(f"[CORPUS-AUDIT] Packs={len(pack_reports)} TotalPassages={total_docs}")
    hdr = f"{'Pack':<30} {'Docs':>7} {'Tpl%':>6} {'Media%':>7} {'HTML%':>6} {'Forum%':>7} {'Stub%':>6} {'>768%':>6} {'NoHdr%':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in pack_reports:
        rt = r["rates"]
        print(
            f"{r['file']:<30} {r['passages']:>7} "
            f"{rt['raw_wikitext_template']*100:>5.2f}% "
            f"{rt['raw_wiki_media_table']*100:>6.2f}% "
            f"{rt['raw_html_entities']*100:>5.2f}% "
            f"{rt['forum_meta_chatter']*100:>6.2f}% "
            f"{rt['too_short_stub']*100:>5.2f}% "
            f"{rt['oversized_over_768']*100:>5.2f}% "
            f"{rt['missing_bracket_header']*100:>6.2f}%"
        )
    print("-" * len(hdr))
    print(
        f"{'TOTAL':<30} {total_docs:>7} "
        f"{total_rates['raw_wikitext_template']*100:>5.2f}% "
        f"{total_rates['raw_wiki_media_table']*100:>6.2f}% "
        f"{total_rates['raw_html_entities']*100:>5.2f}% "
        f"{total_rates['forum_meta_chatter']*100:>6.2f}% "
        f"{total_rates['too_short_stub']*100:>5.2f}% "
        f"{total_rates['oversized_over_768']*100:>5.2f}% "
        f"{total_rates['missing_bracket_header']*100:>6.2f}%"
    )

    report = {
        "data_dir": str(data_dir),
        "packs_scanned": len(pack_reports),
        "total_passages": total_docs,
        "total_counts": totals,
        "total_rates": total_rates,
        "packs": pack_reports,
    }
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[SAVED] {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
