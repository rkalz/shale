#!/usr/bin/env python3
"""Mine natural-QA, cross-register Simple<->Full Wiki, section-heading, ICT, and
question-only StackExchange pairs for Shale's lowercase hard-negative embedder v2.

100% local human-authored data; zero external LLM text; strictly eval-disjoint
across all 53 eval/val files (asserts eval_collisions == 0).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
PYDEPS = DATA_DIR / ".pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

_DESKTOP = str(Path(__file__).resolve().parent)
if _DESKTOP not in sys.path:
    sys.path.insert(0, _DESKTOP)

from build_hint_faith_corpus import load_eval_exclusions, norm_key  # noqa: E402


def clean_clip(s: str, max_len: int = 560) -> str:
    s = re.sub(r"\s+", " ", (s or "").replace("\r", " ").replace("\n", " ")).strip()
    if len(s) > max_len:
        cut = s.rfind(". ", 0, max_len)
        s = s[: cut + 1].strip() if cut >= max_len // 2 else s[:max_len].strip()
    return s


def first_sentence(txt: str, min_len: int = 24, max_len: int = 220) -> str:
    txt = clean_clip(txt, max_len + 120)
    m = re.search(r"[.?!]\s+", txt)
    s = txt[: m.start() + 1].strip() if m else txt[:max_len].strip()
    if len(s) < min_len or len(s) > max_len:
        return ""
    return s


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mine_squad(path: Path, excl: Set[str], cap: int, rng: random.Random) -> List[Dict[str, str]]:
    import pyarrow.parquet as pq

    out: List[Dict[str, str]] = []
    if not path.exists():
        return out
    rows = pq.read_table(str(path), columns=["title", "context", "question", "answers"]).to_pylist()
    rng.shuffle(rows)
    seen_q: Set[str] = set()
    for r in rows:
        ans = r.get("answers") or {}
        if not (isinstance(ans, dict) and ans.get("text")):
            continue
        q = clean_clip(str(r.get("question") or ""), 240)
        ti = clean_clip(str(r.get("title") or ""), 120).replace("_", " ")
        ctx = clean_clip(str(r.get("context") or ""), 560)
        nk = norm_key(q)
        if len(q) < 12 or len(ctx) < 80 or not nk or nk in excl or nk in seen_q:
            continue
        seen_q.add(nk)
        pos = f"{ti}: {ctx}" if ti else ctx
        out.append({"query": q, "positive": pos, "source": "squad_v2_train"})
        if len(out) >= cap:
            break
    return out


def mine_sciq_coqa(sciq_p: Path, coqa_p: Path, excl: Set[str], cap: int, rng: random.Random) -> List[Dict[str, str]]:
    import pyarrow.parquet as pq

    out: List[Dict[str, str]] = []
    if sciq_p.exists():
        rows = pq.read_table(str(sciq_p), columns=["question", "support"]).to_pylist()
        rng.shuffle(rows)
        for r in rows:
            q = clean_clip(str(r.get("question") or ""), 240)
            sup = clean_clip(str(r.get("support") or ""), 560)
            if len(q) >= 12 and len(sup) >= 80 and norm_key(q) not in excl:
                out.append({"query": q, "positive": sup, "source": "sciq_train"})
    if coqa_p.exists():
        lines = coqa_p.read_text(encoding="utf-8", errors="ignore").splitlines()
        rng.shuffle(lines)
        for ln in lines:
            if len(out) >= cap:
                break
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            story = clean_clip(str(obj.get("story") or ""), 560)
            qs = obj.get("questions") or []
            if len(story) < 80 or not qs:
                continue
            q0 = qs[0].get("input_text", "") if isinstance(qs[0], dict) else str(qs[0])
            q = clean_clip(q0, 240)
            if len(q) >= 12 and norm_key(q) not in excl:
                out.append({"query": q, "positive": story, "source": "coqa_train"})
    return out[:cap]


def load_simple_wiki_map(path: Path, excl: Set[str]) -> Dict[str, str]:
    import pyarrow.parquet as pq

    mp: Dict[str, str] = {}
    if not path.exists():
        return mp
    tbl = pq.read_table(str(path), columns=["title", "text"])
    for ti, tx in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist()):
        t = clean_clip(str(ti or ""), 120)
        kt = norm_key(t)
        if len(kt) < 3 or kt in excl or kt in mp:
            continue
        fs = first_sentence(str(tx or ""), 24, 220)
        if fs and norm_key(fs) not in excl:
            mp[kt] = fs
    return mp


_SKIP_SECS = {
    "see also", "references", "external links", "further reading",
    "notes", "bibliography", "sources", "gallery", "citations",
}


def mine_enwiki_v2(
    enwiki_dir: Path, simple_map: Dict[str, str], excl: Set[str],
    cap_simple: int, cap_sec: int, cap_ict: int, rng: random.Random,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    import pyarrow.parquet as pq

    p_simple: List[Dict[str, str]] = []
    p_sec: List[Dict[str, str]] = []
    p_ict: List[Dict[str, str]] = []
    shards = sorted(enwiki_dir.rglob("*.parquet"))
    rng.shuffle(shards)
    for sp in shards:
        if len(p_simple) >= cap_simple and len(p_sec) >= cap_sec and len(p_ict) >= cap_ict:
            break
        try:
            pf = pq.ParquetFile(str(sp))
            cols = set(pf.schema_arrow.names)
            if "title" not in cols or "text" not in cols:
                continue
            for rg in range(pf.num_row_groups):
                if len(p_simple) >= cap_simple and len(p_sec) >= cap_sec and len(p_ict) >= cap_ict:
                    break
                tbl = pf.read_row_group(rg, columns=["title", "text"])
                for ti_r, tx_r in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist()):
                    ti = clean_clip(str(ti_r or ""), 120)
                    kt = norm_key(ti)
                    if len(ti) < 3 or not kt or kt in excl:
                        continue
                    raw = str(tx_r or "")
                    if len(raw) < 260:
                        continue
                    parts = raw.split("\n\n")
                    lead = clean_clip(parts[0], 560)
                    if len(p_simple) < cap_simple and kt in simple_map and len(lead) >= 120:
                        sq = simple_map[kt]
                        if norm_key(sq) != norm_key(lead[: len(sq)]):
                            p_simple.append({"query": sq, "positive": f"{ti}: {lead}", "source": "simple_full_wiki"})
                    if len(p_ict) < cap_ict and len(lead) >= 220 and rng.random() < 0.08:
                        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", lead) if len(x.strip()) >= 30]
                        if len(sents) >= 3:
                            idx = rng.randint(1, len(sents) - 1)
                            q = clean_clip(sents[idx], 220)
                            rest = clean_clip(" ".join(sents[:idx] + sents[idx + 1 :]), 520)
                            if len(q) >= 30 and len(rest) >= 100 and norm_key(q) not in excl:
                                p_ict.append({"query": q, "positive": f"{ti}: {rest}", "source": "enwiki_ict"})
                    if len(p_sec) < cap_sec and rng.random() < 0.08:
                        cur_h = ""
                        for blk in parts[1:]:
                            bl = blk.strip()
                            if not bl:
                                continue
                            if len(bl) <= 60 and "\n" not in bl and not bl.endswith("."):
                                cur_h = bl.strip("= ").strip()
                                continue
                            if cur_h and cur_h.lower() not in _SKIP_SECS and len(bl) >= 140:
                                q = clean_clip(f"{ti} {cur_h}", 160)
                                pos = f"{ti}: {clean_clip(bl, 520)}"
                                if norm_key(q) not in excl:
                                    p_sec.append({"query": q, "positive": pos, "source": "enwiki_section"})
                                    break
        except Exception as exc:
            print(f"  [WARN] skip {sp.name}: {exc}", flush=True)
    return p_simple[:cap_simple], p_sec[:cap_sec], p_ict[:cap_ict]


def mine_se_questions(addon_dir: Path, raw_dir: Path, excl: Set[str], cap: int) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    shards = sorted(list(raw_dir.glob("se_*.json.gz")) + list(addon_dir.glob("se_*.json.gz")))
    for sp in shards:
        if len(out) >= cap:
            break
        try:
            with gzip.open(sp, "rt", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if len(out) >= cap:
                        break
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    meta = obj.get("metadata") or {}
                    title = clean_clip(str(meta.get("title") or ""), 200)
                    txt = str(obj.get("text") or "").strip()
                    if not title:
                        parts = [p.strip() for p in re.split(r"\n{2,}", txt) if p.strip()]
                        if len(parts) < 2:
                            continue
                        title = clean_clip(parts[0], 200)
                        body = clean_clip(" ".join(parts[1:]), 540)
                    else:
                        body = clean_clip(txt, 540)
                    if not title.endswith("?") or len(title) < 16 or len(body) < 100:
                        continue
                    if norm_key(title) in excl or "don't have the reputation" in body.lower():
                        continue
                    out.append({"query": title, "positive": body, "source": "stackexchange_q"})
        except Exception as exc:
            print(f"  [WARN] skip {sp.name}: {exc}", flush=True)
    return out[:cap]


def main() -> int:
    ap = argparse.ArgumentParser(description="Build eval-disjoint v2 natural-QA + paraphrase embedder pairs.")
    ap.add_argument("--data-dir", default="/mnt/f/shale-data")
    ap.add_argument("--cap-squad", type=int, default=80_000)
    ap.add_argument("--cap-sciq-coqa", type=int, default=20_000)
    ap.add_argument("--cap-simple", type=int, default=55_000)
    ap.add_argument("--cap-sec", type=int, default=35_000)
    ap.add_argument("--cap-ict", type=int, default=35_000)
    ap.add_argument("--cap-se", type=int, default=40_000)
    ap.add_argument("--scale-1m", action="store_true", help="Use scaled caps (~900K-1M pairs) for Wave 17 GPU embedder")
    ap.add_argument("--out", default="contrastive_pairs.jsonl", help="Output JSONL filename inside <data-dir>/embedder/")
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()
    if args.scale_1m:
        args.cap_squad = 100_000
        args.cap_sciq_coqa = 30_000
        args.cap_simple = 140_000
        args.cap_sec = 280_000
        args.cap_ict = 300_000
        args.cap_se = 180_000

    t0 = time.time()
    dd = Path(args.data_dir)
    rng = random.Random(args.seed)
    excl, n_files = load_eval_exclusions(dd)
    print(f"[EMB-V2] Loaded {len(excl):,} exclusions from {n_files} eval/val files", flush=True)

    p_sq = mine_squad(dd / "v7" / "raw_addon" / "sft_squad_v2.parquet", excl, args.cap_squad, rng)
    print(f"  squad_v2_train: {len(p_sq):,}", flush=True)
    p_sc = mine_sciq_coqa(
        dd / "v7" / "raw_addon" / "sft_sciq.parquet",
        dd / "v7" / "raw_addon" / "coqa_train_cache.jsonl",
        excl, args.cap_sciq_coqa, rng,
    )
    print(f"  sciq+coqa:      {len(p_sc):,}", flush=True)
    simple_map = load_simple_wiki_map(dd / "v7" / "raw_addon" / "wiki_simple.parquet", excl)
    print(f"  simple_map:     {len(simple_map):,} unique titles", flush=True)
    p_sm, p_sec, p_ict = mine_enwiki_v2(
        dd / "v7" / "raw_enwiki_full", simple_map, excl,
        args.cap_simple, args.cap_sec, args.cap_ict, rng,
    )
    print(f"  simple_full:    {len(p_sm):,} | enwiki_sec: {len(p_sec):,} | enwiki_ict: {len(p_ict):,}", flush=True)
    p_se = mine_se_questions(dd / "v7" / "raw_addon", dd / "v7" / "raw", excl, args.cap_se)
    print(f"  stackexchange_q:{len(p_se):,}", flush=True)

    all_pairs = p_sq + p_sc + p_sm + p_sec + p_ict + p_se
    rng.shuffle(all_pairs)
    collisions = sum(1 for r in all_pairs if norm_key(r["query"]) in excl)
    assert collisions == 0, f"Detected {collisions} eval collisions!"

    out_dir = dd / "embedder"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / args.out
    tmp = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in all_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_jsonl)

    counts: Dict[str, int] = {}
    for r in all_pairs:
        s = r["source"]
        counts[s] = counts.get(s, 0) + 1
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% local human-authored; natural QA + cross-register paraphrase; zero external LLM; strictly eval-disjoint",
        "eval_files_checked": n_files,
        "eval_exclusion_keys": len(excl),
        "eval_collisions": collisions,
        "total_pairs": len(all_pairs),
        "source_counts": counts,
        "bytes": out_jsonl.stat().st_size,
        "sha256": sha256_file(out_jsonl),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "embedder_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[EMB-V2] DONE in {manifest['elapsed_sec']}s | total={len(all_pairs):,} {counts} | collisions={collisions}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
