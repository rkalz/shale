#!/usr/bin/env python3
"""Download all 41 CC-BY-SA English Wikipedia 20231101 parquet shards to F:\\shale-data\\v7\\raw_enwiki_full."""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
import time
from pathlib import Path
from typing import List, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
PYDEPS = DATA_DIR / ".pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

from huggingface_hub import hf_hub_download  # noqa: E402

REPO_ID = "wikimedia/wikipedia"
PREFIX = "20231101.en"
N_SHARDS = 41


def fetch_one(idx: int, out_dir: Path) -> Tuple[int, str, float, int]:
    fname = f"{PREFIX}/train-{idx:05d}-of-{N_SHARDS:05d}.parquet"
    dest = out_dir / fname
    if dest.exists() and dest.stat().st_size > 10_000_000:
        return idx, "cached", 0.0, dest.stat().st_size
    t0 = time.time()
    for attempt in range(3):
        try:
            path = hf_hub_download(
                repo_id=REPO_ID,
                filename=fname,
                repo_type="dataset",
                local_dir=str(out_dir),
            )
            sz = Path(path).stat().st_size
            return idx, "ok", time.time() - t0, sz
        except Exception as exc:
            if attempt == 2:
                return idx, f"err:{exc}", time.time() - t0, 0
            time.sleep(2.0 * (attempt + 1))
    return idx, "err:unknown", time.time() - t0, 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch wikimedia/wikipedia 20231101.en parquet shards.")
    ap.add_argument("--out-dir", default="/mnt/f/shale-data/v7/raw_enwiki_full")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-shards", type=int, default=N_SHARDS)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = max(1, min(N_SHARDS, args.max_shards))
    t0 = time.time()
    ok = cached = failed = 0
    total_bytes = 0
    print(f"[FETCH-ENWIKI] Downloading {n} shards -> {out_dir} (workers={args.workers})", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(fetch_one, i, out_dir) for i in range(n)]
        for fut in concurrent.futures.as_completed(futs):
            idx, status, dt, sz = fut.result()
            total_bytes += sz
            if status == "ok":
                ok += 1
            elif status == "cached":
                cached += 1
            else:
                failed += 1
            done = ok + cached + failed
            if status != "cached" or done == n:
                print(
                    f"  [{done:2d}/{n}] shard={idx:02d} status={status} "
                    f"sz={sz / (1024**2):.1f}MB dt={dt:.1f}s tot={total_bytes / (1024**3):.2f}GB",
                    flush=True,
                )
    print(
        f"[FETCH-ENWIKI] DONE in {time.time() - t0:.1f}s | ok={ok} cached={cached} failed={failed} "
        f"total={total_bytes / (1024**3):.2f}GB",
        flush=True,
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
