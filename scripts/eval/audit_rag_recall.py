#!/usr/bin/env python3
"""Diagnose open-domain RAG recall@k and miss modes on a .silrag index (CPU-only)."""

from __future__ import annotations

import argparse
import json
import mmap
import re
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


def normalize_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def hit_any_alias(doc_text: str, aliases: List[str]) -> bool:
    if not doc_text:
        return False
    dn = f" {normalize_text(doc_text)} "
    for a in aliases:
        an = normalize_text(a)
        if an and f" {an} " in dn:
            return True
    return False


def has_cap_entity(query: str) -> Tuple[bool, bool]:
    words = [w.strip("?,.;:'\"()[]{}") for w in query.split()]
    caps = [i for i, w in enumerate(words) if i > 0 and w and w[0].isupper() and any(c.islower() for c in w)]
    consec = any(caps[j + 1] == caps[j] + 1 for j in range(len(caps) - 1))
    return bool(caps), consec


def _win_path(p: Path) -> str:
    s = str(p.resolve())
    if s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
        return f"{s[5].upper()}:/" + s[7:]
    return s


def run_rag_tsv(shale: str, rag: str, items: List[Dict[str, Any]], k: int,
                rag_embed: str = "", bpe: str = "") -> Tuple[Dict[str, str], float]:
    is_win = shale.lower().endswith(".exe")
    base_dir = Path("/mnt/c/Users/aleez/.gemini/antigravity/brain/1a9cf4b9-5cbf-4237-a3b0-66c95045f6a5/scratch") if is_win and Path("/mnt/c").exists() else None
    with tempfile.TemporaryDirectory(dir=str(base_dir) if base_dir else None) as td:
        tmp = Path(td)
        in_tsv = tmp / f"q_k{k}.tsv"
        out_tsv = tmp / f"r_k{k}.tsv"
        with in_tsv.open("w", encoding="utf-8", newline="\n") as f:
            for it in items:
                q = str(it["question"]).replace("\t", " ").replace("\n", " ").replace("\r", " ").strip()
                f.write(f"{it['id']}\t{q}\n")
        rag_arg = _win_path(Path(rag)) if is_win and rag.startswith("/mnt/") else rag
        in_arg = _win_path(in_tsv) if is_win else str(in_tsv)
        out_arg = _win_path(out_tsv) if is_win else str(out_tsv)
        t0 = time.time()
        cmd = [shale, "--rag-query-tsv", rag_arg, in_arg, out_arg, "--rag-k", str(k)]
        if rag_embed and bpe:
            emb_arg = _win_path(Path(rag_embed)) if is_win and rag_embed.startswith("/mnt/") else rag_embed
            bpe_arg = _win_path(Path(bpe)) if is_win and bpe.startswith("/mnt/") else bpe
            cmd += ["--rag-embed", emb_arg, "--bpe", bpe_arg]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
        dt = time.time() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"--rag-query-tsv k={k} failed (rc={proc.returncode}):\n{proc.stdout}")
        res: Dict[str, str] = {}
        for ln in out_tsv.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.split("\t", 2)
            if len(parts) >= 3:
                res[parts[0]] = parts[2]
            elif len(parts) == 2:
                res[parts[0]] = ""
        return res, dt


def audit_corpus_ceiling(rag_path: str, miss_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Scan a SILRAG v1 arena to separate corpus-absent vs BM25-retrieval misses."""
    if not miss_items:
        return {"checked": 0, "corpus_present_bm25_miss": 0, "corpus_absent": 0}
    stop_len = 3
    p = Path(rag_path)
    if not p.exists() and len(rag_path) >= 3 and rag_path[1] == ":":
        p = Path(f"/mnt/{rag_path[0].lower()}/{rag_path[2:].lstrip('/\\\\').replace(chr(92), '/')}")
    with p.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        hdr = mm[:128]
        magic, ver, _fs, _nf, n_docs, _nt = struct.unpack_from("<IIIIii", hdr, 0)
        if magic != 0x47524C53 or ver not in (1, 2):
            return {"error": f"unsupported silrag header magic={hex(magic)} ver={ver}"}
        _avgdl, _res, _pb, arena_len, _kp, off_do, off_dl = struct.unpack_from("<fIQQQQQ", hdr, 24)
        off_arena = struct.unpack_from("<Q", hdr, 112)[0]
        # Build lowercase anchor/alias lookup pairs per miss
        pending: List[Tuple[int, List[bytes], List[bytes]]] = []
        for idx, it in enumerate(miss_items):
            q_words = [w for w in normalize_text(it["question"]).split() if len(w) > stop_len]
            q_words.sort(key=len, reverse=True)
            anchors = [w.encode("utf-8") for w in q_words[:2]]
            aliases = [normalize_text(a).encode("utf-8") for a in it["aliases"] if len(normalize_text(a)) >= 2]
            if aliases:
                pending.append((idx, anchors, aliases))
        found_bm25: set = set()
        # Scan docs sequentially in arena order using fast bytes lowercase search
        doc_offs = struct.unpack_from(f"<{n_docs}Q", mm, off_do)
        doc_lens = struct.unpack_from(f"<{n_docs}I", mm, off_dl)
        arena_end = off_arena + arena_len
        for did in range(n_docs):
            if len(found_bm25) == len(pending):
                break
            do = off_arena + doc_offs[did]
            dl = doc_lens[did]
            if dl == 0 or do + dl > arena_end:
                continue
            raw_low = mm[do:do + dl].lower()
            for idx, anchors, aliases in pending:
                if idx in found_bm25:
                    continue
                hit_a = any(a in raw_low for a in aliases)
                if not hit_a:
                    continue
                if not anchors or any(q in raw_low for q in anchors):
                    found_bm25.add(idx)
    n_present = len(found_bm25)
    n_absent = len(miss_items) - n_present
    return {
        "checked": len(miss_items),
        "n_docs": n_docs,
        "corpus_present_bm25_miss": n_present,
        "corpus_absent": n_absent,
        "corpus_present_pct": round(100.0 * n_present / max(1, len(miss_items)), 1),
        "corpus_absent_pct": round(100.0 * n_absent / max(1, len(miss_items)), 1),
        "theoretical_corpus_ceiling_pct": round(100.0 * (200 - n_absent) / 200.0, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit .silrag recall@2/@3/@8 and miss modes")
    ap.add_argument("--shale", required=True)
    ap.add_argument("--rag", required=True)
    ap.add_argument("--eval-jsonl", default=r"F:\shale-data\evals\qa\nq_open_val_200.jsonl")
    ap.add_argument("--rag-embed", default="", help="Optional .silemb v1 encoder for hybrid BM25F+Dense")
    ap.add_argument("--bpe", default="", help="Optional .silbpe tokenizer (required with --rag-embed)")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--show-misses", type=int, default=10)
    ap.add_argument("--corpus-ceiling", action="store_true",
                    help="Scan .silrag arena to split not_in_top_8 misses into BM25-miss vs corpus-absent")
    args = ap.parse_args()

    items: List[Dict[str, Any]] = []
    for ln in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        aliases = r.get("answers") or r.get("gold_aliases") or ([r["answer"]] if r.get("answer") else [])
        items.append({"id": str(r.get("id", len(items))), "question": str(r["question"]), "aliases": [str(a) for a in aliases]})

    r2, dt2 = run_rag_tsv(args.shale, args.rag, items, 2, args.rag_embed, args.bpe)
    r3, dt3 = run_rag_tsv(args.shale, args.rag, items, 3, args.rag_embed, args.bpe)
    r8, dt8 = run_rag_tsv(args.shale, args.rag, items, 8, args.rag_embed, args.bpe)

    n = len(items)
    h2 = h3 = h8 = 0
    gated_k2 = gated_k3 = gated_k8 = 0
    ranked_3_only = ranked_4_to_8 = not_in_top_8 = 0
    miss_toks = 0
    miss_cap = miss_consec = 0
    miss_items: List[Dict[str, Any]] = []
    rank_headroom_examples: List[Dict[str, Any]] = []
    gated_examples: List[Dict[str, Any]] = []

    for it in items:
        iid = it["id"]
        d2, d3, d8 = r2.get(iid, ""), r3.get(iid, ""), r8.get(iid, "")
        if not d2.strip():
            gated_k2 += 1
        if not d3.strip():
            gated_k3 += 1
        if not d8.strip():
            gated_k8 += 1
        ok2 = hit_any_alias(d2, it["aliases"])
        ok3 = hit_any_alias(d3, it["aliases"])
        ok8 = hit_any_alias(d8, it["aliases"])
        if ok2:
            h2 += 1
        if ok3:
            h3 += 1
        if ok8:
            h8 += 1
        if not ok2 and ok3:
            ranked_3_only += 1
        if not ok3 and ok8:
            ranked_4_to_8 += 1
            if len(rank_headroom_examples) < args.show_misses:
                rank_headroom_examples.append({"id": iid, "q": it["question"], "ans": it["aliases"][:2]})
        if not ok8:
            not_in_top_8 += 1
            miss_items.append(it)
            miss_toks += len(it["question"].split())
            hc, hcon = has_cap_entity(it["question"])
            if hc:
                miss_cap += 1
            if hcon:
                miss_consec += 1
            if not d8.strip() and len(gated_examples) < args.show_misses:
                gated_examples.append({"id": iid, "q": it["question"], "ans": it["aliases"][:2]})

    report = {
        "rag": args.rag,
        "eval_jsonl": args.eval_jsonl,
        "n_items": n,
        "recall_at_2": round(h2 / max(1, n), 4),
        "recall_at_3": round(h3 / max(1, n), 4),
        "recall_at_8": round(h8 / max(1, n), 4),
        "hits": {"k2": h2, "k3": h3, "k8": h8},
        "elapsed_sec": {"k2": round(dt2, 2), "k3": round(dt3, 2), "k8": round(dt8, 2)},
        "gated_empty": {"k2": gated_k2, "k3": gated_k3, "k8": gated_k8},
        "miss_breakdown": {
            "ranked_3_only": ranked_3_only,
            "ranked_4_to_8": ranked_4_to_8,
            "not_in_top_8": not_in_top_8,
            "miss_mean_q_words": round(miss_toks / max(1, not_in_top_8), 2),
            "miss_has_cap_entity_pct": round(100.0 * miss_cap / max(1, not_in_top_8), 1),
            "miss_has_consec_cap_pct": round(100.0 * miss_consec / max(1, not_in_top_8), 1),
        },
        "ranked_4_to_8_examples": rank_headroom_examples,
        "gated_examples": gated_examples,
    }
    print(f"[RAG-AUDIT] N={n} | recall@2={100*report['recall_at_2']:.1f}% ({h2}/{n}, {dt2:.2f}s) "
          f"| recall@3={100*report['recall_at_3']:.1f}% ({h3}/{n}, {dt3:.2f}s) "
          f"| recall@8={100*report['recall_at_8']:.1f}% ({h8}/{n}, {dt8:.2f}s)")
    print(f"  Gated empty: k2={gated_k2} k3={gated_k3} k8={gated_k8} | "
          f"rank_3_only={ranked_3_only} | rank_4_to_8={ranked_4_to_8} | not_in_top_8={not_in_top_8}")
    print(f"  Miss stats: mean_words={report['miss_breakdown']['miss_mean_q_words']} | "
          f"cap_ent={report['miss_breakdown']['miss_has_cap_entity_pct']}% | "
          f"consec_cap={report['miss_breakdown']['miss_has_consec_cap_pct']}%")
    if rank_headroom_examples:
        print("  Ranking headroom (missed@3, hit@8):")
        for ex in rank_headroom_examples[:5]:
            print(f"    - {ex['q']}  [ans={ex['ans']}]")
    if gated_examples:
        print("  Gated-empty examples (returned 0 chars at k=8):")
        for ex in gated_examples[:5]:
            print(f"    - {ex['q']}  [ans={ex['ans']}]")
    if args.corpus_ceiling:
        ceil = audit_corpus_ceiling(args.rag, miss_items)
        report["corpus_ceiling"] = ceil
        if "error" in ceil:
            print(f"  [CEILING-ERR] {ceil['error']}")
        else:
            tot_pct = 100.0 * (h8 + ceil["corpus_present_bm25_miss"]) / max(1, n)
            print(f"  Corpus ceiling ({ceil['n_docs']} docs): "
                  f"BM25-miss={ceil['corpus_present_bm25_miss']}/{ceil['checked']} ({ceil['corpus_present_pct']}%) | "
                  f"corpus-absent={ceil['corpus_absent']}/{ceil['checked']} ({ceil['corpus_absent_pct']}%) | "
                  f"max_possible_recall={tot_pct:.1f}%")
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"  Saved -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
