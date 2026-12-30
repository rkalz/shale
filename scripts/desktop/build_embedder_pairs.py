#!/usr/bin/env python3
"""Mine strictly eval-disjoint human (query, positive, source) pairs for Shale's 20M contrastive embedder.

Sources (100% local human-authored data, zero external LLM distillation):
  - enwiki26_*.parquet   (title/opening-sentence -> overview/section body)
  - se_*.json.gz         (StackExchange title -> body/answer prose)
  - sft_squad_v2.parquet (answerable question -> context paragraph)
  - sft_sciq.parquet     (science question -> support paragraph)
  - coqa_train_cache.jsonl (conversational question -> story excerpt)

Excludes ALL 53 eval/val files (asserts eval_collisions == 0).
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


def clean_clip(s: str, max_len: int = 512) -> str:
    s = re.sub(r"\s+", " ", (s or "").replace("\r", " ").replace("\n", " ")).strip()
    if len(s) > max_len:
        cut = s.rfind(". ", 0, max_len)
        s = s[: cut + 1].strip() if cut >= max_len // 2 else s[:max_len].strip()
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
    tbl = pq.read_table(str(path))
    rows = tbl.to_pylist()
    rng.shuffle(rows)
    for r in rows:
        ans = r.get("answers") or {}
        texts = ans.get("text") if isinstance(ans, dict) else []
        if not texts:
            continue
        q = clean_clip(str(r.get("question") or ""), 240)
        ctx = clean_clip(str(r.get("context") or ""), 640)
        if len(q) < 12 or len(ctx) < 80 or norm_key(q) in excl:
            continue
        out.append({"query": q, "positive": ctx, "source": "squad_v2_train"})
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
            sup = clean_clip(str(r.get("support") or ""), 640)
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
            story = clean_clip(str(obj.get("story") or ""), 640)
            qs = obj.get("questions") or []
            if len(story) < 80 or not qs:
                continue
            q0 = qs[0].get("input_text", "") if isinstance(qs[0], dict) else str(qs[0])
            q = clean_clip(q0, 240)
            if len(q) >= 12 and norm_key(q) not in excl:
                out.append({"query": q, "positive": story, "source": "coqa_train"})
    return out[:cap]


def mine_enwiki(raw_dir: Path, excl: Set[str], cap: int, rng: random.Random) -> List[Dict[str, str]]:
    import pyarrow.parquet as pq

    out: List[Dict[str, str]] = []
    shards = sorted(raw_dir.glob("enwiki26_*.parquet"))
    rng.shuffle(shards)
    per_shard = max(1, cap // max(1, len(shards)) + 1000)
    for sp in shards:
        if len(out) >= cap:
            break
        try:
            pf = pq.ParquetFile(str(sp))
            avail = set(pf.schema_arrow.names)
            tcol = "name" if "name" in avail else ("title" if "title" in avail else "")
            if not tcol or "abstract" not in avail:
                continue
            added = 0
            for rg in range(pf.num_row_groups):
                if added >= per_shard or len(out) >= cap:
                    break
                tbl = pf.read_row_group(rg, columns=[tcol, "abstract"])
                for nm, ab in zip(tbl.column(tcol).to_pylist(), tbl.column("abstract").to_pylist()):
                    ti = clean_clip(str(nm or ""), 120)
                    txt = clean_clip(str(ab or ""), 640)
                    if len(ti) < 3 or len(txt) < 160:
                        continue
                    dot = txt.find(". ")
                    if dot < 35 or dot > 260:
                        continue
                    q = ti if (len(ti) >= 12 and rng.random() < 0.45) else f"What is {ti}?"
                    body = txt[dot + 2:].strip()
                    if len(body) < 80 or norm_key(q) in excl or norm_key(ti) in excl:
                        continue
                    out.append({"query": q, "positive": f"[Wiki | {ti}] {body}", "source": "enwiki26_lead"})
                    added += 1
                    if added >= per_shard or len(out) >= cap:
                        break
        except Exception as exc:
            print(f"  [WARN] skip {sp.name}: {exc}", flush=True)
    return out[:cap]


def mine_stackexchange(raw_dir: Path, excl: Set[str], cap: int) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    shards = sorted(raw_dir.glob("se_*.json.gz"))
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
                        body = clean_clip(" ".join(parts[1:]), 640)
                    else:
                        body = clean_clip(txt, 640)
                    if len(title) < 16 or len(body) < 100 or norm_key(title) in excl:
                        continue
                    if "don't have the reputation" in body.lower():
                        continue
                    out.append({"query": title, "positive": body, "source": "stackexchange"})
        except Exception as exc:
            print(f"  [WARN] skip {sp.name}: {exc}", flush=True)
    return out[:cap]


def main() -> int:
    ap = argparse.ArgumentParser(description="Mine eval-disjoint contrastive pairs for Shale's 20M embedder.")
    ap.add_argument("--data-dir", default="/mnt/f/shale-data")
    ap.add_argument("--n-wiki", type=int, default=250_000)
    ap.add_argument("--n-se", type=int, default=150_000)
    ap.add_argument("--n-squad", type=int, default=70_000)
    ap.add_argument("--n-sciq-coqa", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    t0 = time.time()
    dd = Path(args.data_dir)
    rng = random.Random(args.seed)
    excl, n_files = load_eval_exclusions(dd)
    print(f"[EMB-PAIRS] Loaded {len(excl):,} exclusions from {n_files} eval/val files", flush=True)

    p_sq = mine_squad(dd / "v7" / "raw_addon" / "sft_squad_v2.parquet", excl, args.n_squad, rng)
    p_sc = mine_sciq_coqa(
        dd / "v7" / "raw_addon" / "sft_sciq.parquet",
        dd / "v7" / "raw_addon" / "coqa_train_cache.jsonl",
        excl, args.n_sciq_coqa, rng,
    )
    p_wk = mine_enwiki(dd / "v7" / "raw", excl, args.n_wiki, rng)
    p_se = mine_stackexchange(dd / "v7" / "raw", excl, args.n_se)
    all_pairs = p_sq + p_sc + p_wk + p_se
    rng.shuffle(all_pairs)

    collisions = sum(1 for r in all_pairs if norm_key(r["query"]) in excl)
    assert collisions == 0, f"Detected {collisions} eval collisions!"

    out_dir = dd / "embedder"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "contrastive_pairs.jsonl"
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
        "policy": "100% local human-authored; zero external LLM text; strictly eval-disjoint",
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
    print(f"[EMB-PAIRS] DONE in {manifest['elapsed_sec']}s | total={len(all_pairs):,} {counts} | collisions={collisions}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
