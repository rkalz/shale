#!/usr/bin/env python3
"""Download & stage human-authored generalist evals and RLVR training pools on F:\\shale-data\\.

Anti-collapse rule: all sources are human-authored, permissive benchmarks (no unaudited AI dumps).
Outputs:
  F:\\shale-data\\evals\\{arc_easy_test,piqa_valid,hellaswag_valid,gsm8k_test,mbpp_test}.jsonl
  F:\\shale-data\\evals\\{arc_easy_test_250,piqa_valid_250,hellaswag_valid_250,gsm8k_test_100,mbpp_test_100}.jsonl
  F:\\shale-data\\evals\\manifest.json
  F:\\shale-data\\rlvr\\{gsm8k_train,mbpp_train}.jsonl
  F:\\shale-data\\rlvr\\manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "file": path.name,
        "count": len(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def sample_fixed(rows: List[Dict[str, Any]], k: int, seed: int) -> List[Dict[str, Any]]:
    if len(rows) <= k:
        return list(rows)
    rng = random.Random(seed)
    idxs = sorted(rng.sample(range(len(rows)), k))
    return [rows[i] for i in idxs]


def clean_hellaswag_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if m:
        raw = m.group(1).strip().replace(",", "").replace("$", "").strip()
        return raw
    return ""


def fetch_json_url(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "shale-eval-prep/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_hf_parquet_rows(repo: str, config: str, split: str) -> List[Dict[str, Any]]:
    """Fallback loader using datasets-server parquet URLs + pyarrow/pandas if needed."""
    import pyarrow.parquet as pq  # type: ignore

    url = f"https://datasets-server.huggingface.co/parquet?dataset={repo}"
    if config:
        url += f"&config={config}"
    meta = fetch_json_url(url)
    pfiles = [
        pf for pf in meta.get("parquet_files", [])
        if pf.get("split") == split and (not config or pf.get("config") == config)
    ]
    if not pfiles:
        raise RuntimeError(f"No parquet files found for {repo} ({config}) split={split}")
    rows: List[Dict[str, Any]] = []
    tmp_dir = Path.home() / ".cache" / "shale_eval_parquet"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for idx, pf in enumerate(pfiles):
        fname = f"{repo.replace('/', '_')}_{config or 'default'}_{split}_{idx}.parquet"
        dst = tmp_dir / fname
        if not dst.exists() or dst.stat().st_size == 0:
            req = urllib.request.Request(pf["url"], headers={"User-Agent": "shale-eval-prep/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
        table = pq.read_table(dst)
        rows.extend(table.to_pylist())
    return rows


def load_hf_split(repo: str, config: str | None, split: str) -> List[Dict[str, Any]]:
    # Prefer Hugging Face datasets library if installed
    try:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
        return [dict(row) for row in ds]
    except Exception as e_ds:
        print(f"  [INFO] datasets.load_dataset({repo}, {config}, {split}) failed ({e_ds}); trying parquet fallback...")
        return download_hf_parquet_rows(repo, config or "", split)


def build_arc_easy() -> Tuple[List[Dict[str, Any]], str]:
    raw = load_hf_split("allenai/ai2_arc", "ARC-Easy", "test")
    rows: List[Dict[str, Any]] = []
    for r in raw:
        choices_obj = r["choices"]
        labels = list(choices_obj["label"])
        texts = list(choices_obj["text"])
        key = str(r["answerKey"]).strip()
        if key not in labels:
            continue
        gold_idx = labels.index(key)
        rows.append({
            "id": str(r["id"]),
            "prompt": f"Question: {r['question'].strip()}\nAnswer:",
            "choices": [f" {t.strip()}" for t in texts],
            "gold_idx": gold_idx,
        })
    return rows, "allenai/ai2_arc (ARC-Easy, test)"


def build_piqa() -> Tuple[List[Dict[str, Any]], str]:
    candidates = [
        ("baber/piqa", None, "validation"),
        ("lighteval/piqa", None, "validation"),
        ("ybisk/piqa", None, "validation"),
    ]
    last_err = None
    for repo, cfg, split in candidates:
        try:
            raw = load_hf_split(repo, cfg, split)
            rows: List[Dict[str, Any]] = []
            for i, r in enumerate(raw):
                lbl = int(r["label"])
                if lbl not in (0, 1):
                    continue
                rows.append({
                    "id": f"piqa_{i}",
                    "prompt": f"Goal: {str(r['goal']).strip()}\nSolution:",
                    "choices": [f" {str(r['sol1']).strip()}", f" {str(r['sol2']).strip()}"],
                    "gold_idx": lbl,
                })
            if rows:
                return rows, f"{repo} ({split})"
        except Exception as e:
            last_err = e
            print(f"  [WARN] PIQA candidate {repo} failed: {e}")
    raise RuntimeError(f"All PIQA sources failed: {last_err}")


def build_hellaswag() -> Tuple[List[Dict[str, Any]], str]:
    raw = load_hf_split("Rowan/hellaswag", None, "validation")
    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(raw):
        lbl_raw = str(r.get("label", "")).strip()
        if lbl_raw not in ("0", "1", "2", "3"):
            continue
        ctx = clean_hellaswag_text(str(r.get("ctx", "")))
        endings = [f" {clean_hellaswag_text(str(e))}" for e in r["endings"]]
        if len(endings) != 4:
            continue
        rows.append({
            "id": f"hs_{r.get('ind', i)}",
            "prompt": ctx,
            "choices": endings,
            "gold_idx": int(lbl_raw),
        })
    return rows, "Rowan/hellaswag (validation)"


def build_gsm8k(split: str) -> Tuple[List[Dict[str, Any]], str]:
    raw = load_hf_split("openai/gsm8k", "main", split)
    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(raw):
        ans_text = str(r["answer"]).strip()
        gold = extract_gsm8k_gold(ans_text)
        if not gold:
            continue
        rows.append({
            "id": f"gsm8k_{split}_{i}",
            "question": str(r["question"]).strip(),
            "answer_text": ans_text,
            "gold_number": gold,
        })
    return rows, f"openai/gsm8k (main, {split})"


def build_mbpp(splits: List[str], tag: str) -> Tuple[List[Dict[str, Any]], str]:
    rows: List[Dict[str, Any]] = []
    seen_ids = set()
    used_splits: List[str] = []
    for sp in splits:
        try:
            raw = load_hf_split("google-research-datasets/mbpp", "sanitized", sp)
            used_splits.append(sp)
            for r in raw:
                tid = int(r["task_id"])
                if tid in seen_ids:
                    continue
                seen_ids.add(tid)
                prompt = str(r.get("prompt") or r.get("text") or "").strip()
                tlist = list(r.get("test_list") or [])
                timports = list(r.get("test_imports") or [])
                code = str(r.get("code") or "").strip()
                if not prompt or not tlist:
                    continue
                rows.append({
                    "id": f"mbpp_{tid}",
                    "task_id": tid,
                    "prompt": prompt,
                    "test_imports": timports,
                    "test_list": tlist,
                    "reference_code": code,
                })
        except Exception as e:
            print(f"  [WARN] MBPP sanitized split={sp} failed: {e}")
    if not rows:
        raise RuntimeError(f"No MBPP rows loaded for {tag} ({splits})")
    return rows, f"google-research-datasets/mbpp (sanitized, {'+'.join(used_splits)})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=r"F:\shale-data")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_root = Path(args.out_root)
    eval_dir = out_root / "evals"
    rlvr_dir = out_root / "rlvr"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rlvr_dir.mkdir(parents=True, exist_ok=True)

    eval_manifest: Dict[str, Any] = {"seed": args.seed, "datasets": {}}
    rlvr_manifest: Dict[str, Any] = {"seed": args.seed, "datasets": {}}

    print("[1/7] ARC-Easy (test)...")
    arc, arc_src = build_arc_easy()
    eval_manifest["datasets"]["arc_easy_test"] = {
        "source": arc_src,
        "full": write_jsonl(eval_dir / "arc_easy_test.jsonl", arc),
        "fast": write_jsonl(eval_dir / "arc_easy_test_250.jsonl", sample_fixed(arc, 250, args.seed + 1)),
    }
    print(f"  -> {len(arc)} items (fast=250)")

    print("[2/7] PIQA (validation)...")
    piqa, piqa_src = build_piqa()
    eval_manifest["datasets"]["piqa_valid"] = {
        "source": piqa_src,
        "full": write_jsonl(eval_dir / "piqa_valid.jsonl", piqa),
        "fast": write_jsonl(eval_dir / "piqa_valid_250.jsonl", sample_fixed(piqa, 250, args.seed + 2)),
    }
    print(f"  -> {len(piqa)} items (fast=250)")

    print("[3/7] HellaSwag (validation)...")
    hs, hs_src = build_hellaswag()
    eval_manifest["datasets"]["hellaswag_valid"] = {
        "source": hs_src,
        "full": write_jsonl(eval_dir / "hellaswag_valid.jsonl", hs),
        "fast": write_jsonl(eval_dir / "hellaswag_valid_250.jsonl", sample_fixed(hs, 250, args.seed + 3)),
    }
    print(f"  -> {len(hs)} items (fast=250)")

    print("[4/7] GSM8K (test)...")
    gsm_test, gsm_test_src = build_gsm8k("test")
    eval_manifest["datasets"]["gsm8k_test"] = {
        "source": gsm_test_src,
        "full": write_jsonl(eval_dir / "gsm8k_test.jsonl", gsm_test),
        "fast": write_jsonl(eval_dir / "gsm8k_test_100.jsonl", sample_fixed(gsm_test, 100, args.seed + 4)),
    }
    print(f"  -> {len(gsm_test)} items (fast=100)")

    print("[5/7] MBPP sanitized (test)...")
    mbpp_test, mbpp_test_src = build_mbpp(["test"], "test")
    eval_manifest["datasets"]["mbpp_test"] = {
        "source": mbpp_test_src,
        "full": write_jsonl(eval_dir / "mbpp_test.jsonl", mbpp_test),
        "fast": write_jsonl(eval_dir / "mbpp_test_100.jsonl", sample_fixed(mbpp_test, 100, args.seed + 5)),
    }
    print(f"  -> {len(mbpp_test)} items (fast=100)")

    print("[6/7] GSM8K (train) -> RLVR pool...")
    gsm_train, gsm_train_src = build_gsm8k("train")
    rlvr_manifest["datasets"]["gsm8k_train"] = {
        "source": gsm_train_src,
        "full": write_jsonl(rlvr_dir / "gsm8k_train.jsonl", gsm_train),
    }
    print(f"  -> {len(gsm_train)} items")

    print("[7/7] MBPP sanitized (train+prompt+validation) -> RLVR pool...")
    mbpp_train, mbpp_train_src = build_mbpp(["train", "prompt", "validation"], "train")
    # Ensure strict zero overlap with test task_ids
    test_tids = {r["task_id"] for r in mbpp_test}
    mbpp_train = [r for r in mbpp_train if r["task_id"] not in test_tids]
    rlvr_manifest["datasets"]["mbpp_train"] = {
        "source": mbpp_train_src,
        "full": write_jsonl(rlvr_dir / "mbpp_train.jsonl", mbpp_train),
    }
    print(f"  -> {len(mbpp_train)} disjoint items")

    (eval_dir / "manifest.json").write_text(json.dumps(eval_manifest, indent=2), encoding="utf-8")
    (rlvr_dir / "manifest.json").write_text(json.dumps(rlvr_manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote manifests -> {eval_dir / 'manifest.json'} and {rlvr_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
