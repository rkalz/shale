#!/usr/bin/env python3
"""Stage strictly held-out QA / RAG / multi-turn evaluation benchmarks.

Fetches permissive human-authored validation splits via the HuggingFace
datasets-server JSON rows API (stdlib only, no pyarrow required):
  - nq_open_val_200.jsonl            (google-research-datasets/nq_open, validation)
  - hotpot_distractor_val_150.jsonl  (hotpotqa/hotpot_qa, distractor validation)
  - coqa_multiturn_val_150.jsonl     (stanfordnlp/coqa, validation: 30 convs x 5 turns)
  - manifest_qa.json                 (strictly_eval_only metadata + SHA-256 hashes)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "shale-qa-eval-prep/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [item["row"] for item in data.get("rows", []) if "row" in item]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {dataset} ({config}/{split} offset={offset}): {last_err}")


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
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return {
        "file": path.name,
        "count": len(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def build_nq_open(out_dir: Path) -> Dict[str, Any]:
    raw_rows: List[Dict[str, Any]] = []
    for off in (0, 900, 1800, 2700):
        raw_rows.extend(fetch_rows("google-research-datasets/nq_open", "nq_open", "validation", off, 50))
    rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        q = str(r.get("question", "")).strip()
        ans = [str(a).strip() for a in (r.get("answer") or []) if str(a).strip()]
        if not q or not ans:
            continue
        rows.append({
            "id": f"nq_{idx:04d}",
            "question": q,
            "answers": ans,
        })
    rows = rows[:200]
    if len(rows) != 200:
        raise RuntimeError(f"Expected 200 nq_open items, got {len(rows)}")
    meta = write_jsonl(out_dir / "nq_open_val_200.jsonl", rows)
    meta["source"] = "google-research-datasets/nq_open (nq_open/validation)"
    meta["license"] = "Apache-2.0 / CC-BY-SA-3.0"
    print(f"[NQ-Open] wrote {len(rows)} items -> {meta['file']}", flush=True)
    return meta


def _format_hotpot_context(row: Dict[str, Any], max_chars: int = 2200) -> tuple[str, List[str], List[str]]:
    sup_titles: List[str] = []
    for t in (row.get("supporting_facts") or {}).get("title") or []:
        ts = str(t)
        if ts and ts not in sup_titles:
            sup_titles.append(ts)

    ctx_obj = row.get("context") or {}
    titles = ctx_obj.get("title") or []
    sents_list = ctx_obj.get("sentences") or []
    title_to_text: Dict[str, str] = {}
    ordered_titles: List[str] = []
    for t, sents in zip(titles, sents_list):
        ts = str(t)
        body = " ".join(str(s).strip() for s in (sents or []) if str(s).strip())
        if ts and body:
            title_to_text[ts] = body
            ordered_titles.append(ts)

    gold_titles = [t for t in sup_titles if t in title_to_text]
    distractor_titles: List[str] = []
    for t in ordered_titles:
        if t not in gold_titles:
            distractor_titles.append(t)
            break

    blocks: List[tuple[str, str]] = [(t, f"[{t}] {title_to_text[t]}") for t in gold_titles]
    for t in distractor_titles:
        blocks.append((t, f"[{t}] {title_to_text[t]}"))

    # Deterministically place distractor before or after gold passages.
    digest = hashlib.sha256(str(row.get("id", "")).encode("utf-8")).digest()
    if len(blocks) >= 2 and (digest[0] & 1) == 1:
        blocks = [blocks[-1]] + blocks[:-1]

    parts: List[str] = []
    used = 0
    for _, text in blocks:
        sep = 1 if parts else 0
        rem = max_chars - used - sep
        if rem < 120:
            break
        if len(text) > rem:
            cut = text.rfind(" ", rem // 2, rem)
            text = text[: cut if cut > 0 else rem].rstrip()
        parts.append(text)
        used += len(text) + sep
    return "\n".join(parts), gold_titles, distractor_titles


def build_hotpot_distractor(out_dir: Path) -> Dict[str, Any]:
    raw_rows: List[Dict[str, Any]] = []
    for off in (0, 2500, 5000):
        raw_rows.extend(fetch_rows("hotpotqa/hotpot_qa", "distractor", "validation", off, 50))
    rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        q = str(r.get("question", "")).strip()
        ans = str(r.get("answer", "")).strip()
        if not q or not ans:
            continue
        ctx, gold_t, dist_t = _format_hotpot_context(r, max_chars=2200)
        if not ctx or not gold_t:
            continue
        rows.append({
            "id": str(r.get("id", f"hotpot_{idx:04d}")),
            "question": q,
            "answers": [ans],
            "type": str(r.get("type", "")),
            "level": str(r.get("level", "")),
            "gold_titles": gold_t,
            "distractor_titles": dist_t,
            "context": ctx,
        })
    rows = rows[:150]
    if len(rows) < 140:
        raise RuntimeError(f"Expected ~150 hotpotqa items, got {len(rows)}")
    meta = write_jsonl(out_dir / "hotpot_distractor_val_150.jsonl", rows)
    meta["source"] = "hotpotqa/hotpot_qa (distractor/validation)"
    meta["license"] = "CC-BY-SA-4.0"
    print(f"[HotpotQA] wrote {len(rows)} items -> {meta['file']}", flush=True)
    return meta


def build_coqa_multiturn(out_dir: Path) -> Dict[str, Any]:
    raw_rows: List[Dict[str, Any]] = []
    for off in (0, 100):
        raw_rows.extend(fetch_rows("stanfordnlp/coqa", "default", "validation", off, 100))

    by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in raw_rows:
        story = str(r.get("story", "")).strip()
        qs = r.get("questions") or []
        ans_list = (r.get("answers") or {}).get("input_text") or []
        if not story or len(story) > 2200 or len(qs) < 5 or len(ans_list) < 5:
            continue
        turns = []
        ok = True
        for ti in range(5):
            qt = str(qs[ti]).strip()
            at = str(ans_list[ti]).strip()
            if not qt or not at:
                ok = False
                break
            turns.append({"turn": ti + 1, "question": qt, "answers": [at]})
        if ok:
            src = str(r.get("source", "unknown")).strip().lower()
            by_src[src].append({"source": src, "story": story, "turns": turns})

    rng = random.Random(2026)
    for src in by_src:
        rng.shuffle(by_src[src])

    selected: List[Dict[str, Any]] = []
    src_keys = sorted(by_src.keys())
    cursors = {k: 0 for k in src_keys}
    while len(selected) < 30:
        added = False
        for k in src_keys:
            if len(selected) >= 30:
                break
            pos = cursors[k]
            if pos < len(by_src[k]):
                item = by_src[k][pos]
                cursors[k] = pos + 1
                selected.append({
                    "id": f"coqa_{len(selected):03d}",
                    "source": item["source"],
                    "story": item["story"],
                    "turns": item["turns"],
                })
                added = True
        if not added:
            break

    if len(selected) != 30:
        raise RuntimeError(f"Expected 30 CoQA conversations, got {len(selected)}")
    meta = write_jsonl(out_dir / "coqa_multiturn_val_150.jsonl", selected)
    meta["conversations"] = len(selected)
    meta["turns_total"] = sum(len(x["turns"]) for x in selected)
    meta["source"] = "stanfordnlp/coqa (default/validation)"
    meta["license"] = "MIT / CC-BY-SA-4.0"
    print(f"[CoQA] wrote {len(selected)} conversations ({meta['turns_total']} turns) -> {meta['file']}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage strictly held-out QA/RAG eval datasets.")
    ap.add_argument("--out-dir", default="/mnt/f/shale-data/evals/qa", help="Destination directory for QA eval JSONL files")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nq_meta = build_nq_open(out_dir)
    hp_meta = build_hotpot_distractor(out_dir)
    cq_meta = build_coqa_multiturn(out_dir)

    manifest = {
        "strictly_eval_only": True,
        "purpose": "Held-out open-domain QA, multi-doc RAG, and multi-turn conversational QA evaluation",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_items": nq_meta["count"] + hp_meta["count"] + cq_meta["turns_total"],
        "datasets": {
            "nq_open": nq_meta,
            "hotpot_distractor": hp_meta,
            "coqa_multiturn": cq_meta,
        },
    }
    mpath = out_dir / "manifest_qa.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] manifest written -> {mpath} (total_items={manifest['total_items']})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
