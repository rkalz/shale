#!/usr/bin/env python3
"""50-item Live-Chat RAG Recall Probe (sequels/numbered, disambig traps, idioms).

Compares two (shale_bin, silrag_index) pairs head-to-head on R@1, R@3,
gated_empty, and doc1_disambig_hijack using --rag-query-tsv (CPU-only).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

DEFAULT_PROBES_PATH = Path("/mnt/f/shale-data/evals/tier2/rag_live_probes.jsonl")
DISAMBIG_RE = re.compile(
    r"(?:\(disambiguation\)|\b(?:may|usually|can)\s+(?:also\s+)?refer\s+to:|\bmost\s+commonly\s+refers\s+to:)",
    re.IGNORECASE,
)


def to_bin_path(p: str, is_win_exe: bool) -> str:
    if is_win_exe and p.startswith("/mnt/") and len(p) >= 7 and p[6] == "/":
        return f"{p[5].upper()}:\\" + p[7:].replace("/", "\\")
    return p


def build_default_probes() -> List[Dict[str, Any]]:
    sequels: List[Tuple[str, List[str]]] = [
        ("When did Halo 3 come out?", ["halo 3", "2007"]),
        ("What is Halo 2?", ["halo 2", "2004"]),
        ("Tell me about PlayStation 2.", ["playstation 2", "sony", "2000"]),
        ("When was PlayStation 3 released?", ["playstation 3", "2006", "sony"]),
        ("What is Windows 7?", ["windows 7", "microsoft", "2009"]),
        ("When was Windows 95 released?", ["windows 95", "1995", "microsoft"]),
        ("What was Apollo 8?", ["apollo 8", "1968"]),
        ("When did Apollo 11 land on the Moon?", ["apollo 11", "1969"]),
        ("What happened to Apollo 13?", ["apollo 13", "1970"]),
        ("When did World War 2 end?", ["world war ii", "world war 2", "1945"]),
        ("When was the iPhone 4 released?", ["iphone 4", "2010", "apple"]),
        ("When did Toy Story 2 come out?", ["toy story 2", "1999", "pixar"]),
        ("Tell me about Super Mario Bros 3.", ["super mario bros. 3", "super mario bros 3", "1988", "nintendo"]),
        ("When was Final Fantasy 7 released?", ["final fantasy vii", "final fantasy 7", "1997"]),
        ("What is DirectX 12?", ["directx 12", "microsoft"]),
        ("What is USB 3?", ["usb 3", "superspeed"]),
    ]
    traps: List[Tuple[str, List[str]]] = [
        ("Tell me about Halo.", ["halo", "bungie", "game", "optical", "ring"]),
        ("Tell me about Mercury.", ["mercury", "planet", "element", "chemical"]),
        ("Tell me about Saturn.", ["saturn", "planet", "ring", "solar"]),
        ("What is Python?", ["python", "programming", "language", "snake"]),
        ("What is Java?", ["java", "programming", "island", "language"]),
        ("Tell me about Apple.", ["apple", "company", "fruit", "tree", "cupertino"]),
        ("Tell me about Mars.", ["mars", "planet", "solar", "red"]),
        ("Tell me about Titan.", ["titan", "saturn", "moon", "largest"]),
        ("Tell me about Phoenix.", ["phoenix", "arizona", "bird", "mytholog"]),
        ("Tell me about Jaguar.", ["jaguar", "cat", "car", "animal", "mammal"]),
        ("Tell me about Amazon.", ["amazon", "river", "company", "rainforest"]),
        ("Tell me about Oracle.", ["oracle", "company", "database", "ancient"]),
        ("What is Rust?", ["rust", "programming", "iron", "oxide"]),
        ("What is Go?", ["go", "programming", "board game", "google"]),
        ("Tell me about Doom.", ["doom", "video game", "id software", "1993"]),
        ("When did Doom 3 come out?", ["doom 3", "2004", "id software"]),
    ]
    idioms: List[Tuple[str, List[str]]] = [
        ("What does the phrase 'break a leg' mean?", ["good luck", "luck", "perform", "theatr"]),
        ("What does the phrase 'bite the bullet' mean?", ["accept", "negative", "endure", "unpleasant", "difficult"]),
        ("Why do people say 'once in a blue moon'?", ["rare", "rarely", "infrequent"]),
        ("What does the phrase 'spill the beans' mean?", ["secret", "reveal", "disclose"]),
        ("What does 'under the weather' mean?", ["ill", "sick", "unwell", "cold", "flu"]),
        ("What does 'hit the sack' mean?", ["sleep", "bed"]),
        ("What does 'piece of cake' mean?", ["easy", "simple", "effortless"]),
        ("What does 'burn the midnight oil' mean?", ["late", "night", "work", "study"]),
        ("What does 'cost an arm and a leg' mean?", ["expensive", "cost", "money"]),
        ("What does 'let the cat out of the bag' mean?", ["secret", "reveal", "disclose"]),
        ("What does 'bark up the wrong tree' mean?", ["wrong", "mistaken", "error"]),
        ("What does 'cut corners' mean?", ["cheap", "shortcut", "quality", "save"]),
        ("What does 'a blessing in disguise' mean?", ["good", "bad", "fortunate"]),
        ("What does 'miss the boat' mean?", ["opportunity", "chance", "too late"]),
        ("What does 'on cloud nine' mean?", ["happy", "joy", "elated", "bliss"]),
        ("What does 'pull someone's leg' mean?", ["joke", "tease", "kid", "fool"]),
        ("What does 'cold feet' mean?", ["nervous", "doubt", "hesitat", "fear"]),
        ("What does 'beat around the bush' mean?", ["avoid", "indirect", "main point"]),
    ]
    out: List[Dict[str, Any]] = []
    for i, (q, kws) in enumerate(sequels):
        out.append({"id": f"seq_{i:02d}", "bucket": "sequel_numbered", "query": q, "expect_kws": kws})
    for i, (q, kws) in enumerate(traps):
        out.append({"id": f"trap_{i:02d}", "bucket": "disambig_trap", "query": q, "expect_kws": kws})
    for i, (q, kws) in enumerate(idioms):
        out.append({"id": f"idm_{i:02d}", "bucket": "idiom_phrase", "query": q, "expect_kws": kws})
    return out


def ensure_probes(path: Path) -> List[Dict[str, Any]]:
    if path.exists():
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    probes = build_default_probes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in probes) + "\n", encoding="utf-8")
    return probes


def _unescape_tsv(s: str) -> str:
    return s.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r").replace("\\\\", "\\")


def score_results(probes: List[Dict[str, Any]], rows_by_id: Dict[str, Tuple[int, str]]) -> Dict[str, Any]:
    by_bucket: Dict[str, Dict[str, int]] = collections.defaultdict(
        lambda: {"n": 0, "hit": 0, "empty": 0, "disambig_doc1": 0}
    )
    misses: List[Dict[str, Any]] = []
    for p in probes:
        pid = p["id"]
        bkt = p["bucket"]
        hits, ctx_raw = rows_by_id.get(pid, (0, ""))
        ctx = _unescape_tsv(ctx_raw)
        low = ctx.lower()
        doc1 = ctx.split("\n", 1)[0][:320] if ctx else ""
        is_hit = bool(hits > 0 and any(k.lower() in low for k in p["expect_kws"]))
        is_empty = hits == 0 or not ctx.strip()
        is_dis = bool(doc1 and DISAMBIG_RE.search(doc1))
        st = by_bucket[bkt]
        st["n"] += 1
        st["hit"] += int(is_hit)
        st["empty"] += int(is_empty)
        st["disambig_doc1"] += int(is_dis)
        if not is_hit or is_dis:
            misses.append({"id": pid, "bucket": bkt, "query": p["query"], "hits": hits, "disambig_doc1": is_dis, "head": doc1[:110]})

    tot_n = sum(v["n"] for v in by_bucket.values())
    tot_h = sum(v["hit"] for v in by_bucket.values())
    tot_e = sum(v["empty"] for v in by_bucket.values())
    tot_d = sum(v["disambig_doc1"] for v in by_bucket.values())
    return {
        "n": tot_n,
        "hit": tot_h,
        "recall": round(tot_h / max(1, tot_n), 4),
        "empty": tot_e,
        "disambig_doc1": tot_d,
        "buckets": {k: {**v, "recall": round(v["hit"] / max(1, v["n"]), 4)} for k, v in sorted(by_bucket.items())},
        "misses_sample": misses[:12],
    }


def eval_index(label: str, shale_bin: str, index_path: str, probes: List[Dict[str, Any]]) -> Dict[str, Any]:
    is_win = shale_bin.lower().endswith(".exe")
    out: Dict[str, Any] = {"label": label, "shale": shale_bin, "index": index_path}
    with tempfile.TemporaryDirectory() as td:
        in_tsv = Path(td) / "in.tsv"
        in_tsv.write_text("\n".join(f"{p['id']}\t{p['query']}" for p in probes) + "\n", encoding="utf-8")
        # Pass Windows-visible path when invoking .exe from WSL
        in_arg = to_bin_path(str(in_tsv), is_win)
        if is_win and in_arg.startswith("/tmp/"):
            win_tmp = Path("/mnt/f/shale-data/evals/results/_tmp_live_probes")
            win_tmp.mkdir(parents=True, exist_ok=True)
            in_tsv_w = win_tmp / "in.tsv"
            in_tsv_w.write_text(in_tsv.read_text(encoding="utf-8"), encoding="utf-8")
            in_arg = to_bin_path(str(in_tsv_w), True)
            out_dir = win_tmp
        else:
            out_dir = Path(td)
        for k in (1, 3):
            out_tsv = out_dir / f"out_{label}_k{k}.tsv"
            out_arg = to_bin_path(str(out_tsv), is_win)
            t0 = time.time()
            rc = subprocess.run(
                [shale_bin, "--rag-query-tsv", to_bin_path(index_path, is_win), in_arg, out_arg, "--rag-k", str(k)],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=False,
            )
            dt = round(time.time() - t0, 2)
            if rc.returncode != 0:
                raise RuntimeError(f"--rag-query-tsv failed for {label} k={k}: {rc.stderr}")
            rows_by_id: Dict[str, Tuple[int, str]] = {}
            for ln in out_tsv.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = ln.split("\t", 2)
                if len(parts) == 3:
                    rows_by_id[parts[0]] = (int(parts[1]), parts[2])
            sc = score_results(probes, rows_by_id)
            sc["elapsed_sec"] = dt
            out[f"k{k}"] = sc
            print(
                f"[LIVE-PROBES] {label:<12} k={k} | R@{k}={100.0 * sc['recall']:5.1f}% ({sc['hit']}/{sc['n']}) "
                f"| empty={sc['empty']:2d} | disambig_doc1={sc['disambig_doc1']:2d} | {dt:.2f}s | "
                + " | ".join(f"{b}={v['hit']}/{v['n']}" for b, v in sc["buckets"].items()),
                flush=True,
            )
        if out_dir.name == "_tmp_live_probes":
            for f in out_dir.glob("*"):
                f.unlink(missing_ok=True)
            out_dir.rmdir()
    return out


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="50-item Live-Chat RAG Recall Probe A/B")
    ap.add_argument("--probes", default=str(DEFAULT_PROBES_PATH))
    ap.add_argument("--old-shale", default="build/win/shale.exe")
    ap.add_argument("--old-index", default="/mnt/f/shale-data/rag_open_v7.silrag")
    ap.add_argument("--new-shale", required=True)
    ap.add_argument("--new-index", default="/mnt/f/shale-data/rag_open_v7_next.silrag")
    ap.add_argument("--out", default="/mnt/f/shale-data/evals/results/rag_live_probes_ab.json")
    args = ap.parse_args(argv)

    probes = ensure_probes(Path(args.probes))
    print(f"[LIVE-PROBES] Loaded {len(probes)} probes from {args.probes}", flush=True)
    res_old = eval_index("old_bm25", args.old_shale, args.old_index, probes)
    res_new = eval_index("new_staged", args.new_shale, args.new_index, probes)
    report = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_probes": len(probes), "old": res_old, "new": res_new}
    op = Path(args.out)
    op.parent.mkdir(parents=True, exist_ok=True)
    op.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[SAVED] {op}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
