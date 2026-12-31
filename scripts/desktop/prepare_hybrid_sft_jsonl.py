#!/usr/bin/env python3
"""Build leak-scrubbed sft_hybrid_think_v4.jsonl (80% no-think / 20% think) and val_v7_ood.txt."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent / "harness"))

import lint_post_data as L  # noqa: E402

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
SFT_DIR = V7_DIR / "sft"
EVAL_DIR = DATA_DIR / "evals"

SFT_V9 = SFT_DIR / "sft_v7_balanced_v9.jsonl"
HYBRID_V3 = SFT_DIR / "sft_hybrid_think_v3.jsonl"
LONG_NEEDLE = SFT_DIR / "sft_long_needle_v1.txt"
THINK_V2 = SFT_DIR / "sft_think_v2.txt"
OUT_THINK_V3 = SFT_DIR / "sft_think_v3.jsonl"
OUT_THINK_V3_MANIFEST = V7_DIR / "think_v3_manifest.json"
OUT_HYBRID_V4 = SFT_DIR / "sft_hybrid_think_v4.jsonl"
OUT_OOD_VAL = V7_DIR / "val_v7_ood.txt"
OUT_MANIFEST = V7_DIR / "hybrid_v4_manifest.json"

LEAD_PUNCT_RE = re.compile(r"^\s*[-:,.;!?]+")
THINK_CUE_RE = re.compile(r"<think>", re.IGNORECASE)


def _norm_key(text: str) -> str:
    return " ".join((text or "").lower().split())


def _is_clean_reply(prompt: str, resp: str) -> bool:
    a = (resp or "").strip()
    if len(a) < 8:
        return False
    if LEAD_PUNCT_RE.match(a):
        return False
    if a.count("```") % 2 != 0:
        return False
    if "<|endoftext|>" in prompt or "<|endoftext|>" in a:
        return False
    if "<think>" in a and "</think>" not in a:
        return False
    if "<think>" in a:
        after = a.split("</think>", 1)[1].strip() if "</think>" in a else ""
        if len(after) < 4 or LEAD_PUNCT_RE.match(after):
            return False
    return True


def _load_jsonl(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_long_needle(path: Path, max_rows: int = 500) -> List[Dict[str, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = raw.split("\n\nUser: ")
    rows: List[Dict[str, str]] = []
    for idx, blk in enumerate(blocks):
        txt = blk if idx == 0 else ("User: " + blk)
        pos = txt.find("\nAssistant:")
        if pos == -1:
            continue
        p = txt[: pos + len("\nAssistant:")] + " "
        if "Context:" not in p and "Question:" in p:
            hdr = "User: Read the passage below carefully and answer the question using only the text.\n"
            if p.startswith(hdr):
                p = hdr + "Context: " + p[len(hdr) :]
            elif p.startswith("User: "):
                p = "User: Context: " + p[len("User: ") :]
        a = txt[pos + len("\nAssistant:") :].strip()
        if not p.startswith("User: "):
            continue
        if len(p) + len(a) > 9500:
            continue
        if _is_clean_reply(p, a):
            rows.append({"prompt": p, "response": a, "domain": "long_needle"})
        if len(rows) >= max_rows:
            break
    return rows


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_hybrid_v4(seed: int = 20261604) -> Dict[str, object]:
    rng = random.Random(seed)
    val_bal = V7_DIR / "val_v7_balanced.txt"
    exact_eval, shing_eval = L._load_eval_leaks(EVAL_DIR)
    for line in val_bal.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if len(s) >= 24:
            exact_eval.add(" ".join(L._norm_words(s)))

    def _leaks(prompt: str, resp: str) -> bool:
        return bool(L._is_leak(prompt + " " + resp, exact_eval, shing_eval))

    v3_rows = _load_jsonl(HYBRID_V3)
    think_pool: List[Dict[str, str]] = []
    for r in v3_rows:
        p = str(r.get("prompt", ""))
        a = str(r.get("response", ""))
        if not THINK_CUE_RE.search(p) or "<think>" not in a or "</think>" not in a:
            continue
        if not _is_clean_reply(p, a) or _leaks(p, a):
            continue
        dom = str(r.get("domain", "think"))
        think_pool.append({"prompt": p, "response": a, "domain": dom})
    rng.shuffle(think_pool)
    think_rows = think_pool[:2000]
    think_keys: Set[str] = {_norm_key(r["prompt"]) for r in think_rows}

    v9_rows = _load_jsonl(SFT_V9)
    by_dom: Dict[str, List[Dict[str, str]]] = {}
    for r in v9_rows:
        p = str(r.get("prompt", ""))
        a = str(r.get("response", ""))
        if THINK_CUE_RE.search(p) or "<think>" in a or "</think>" in a:
            continue
        if _norm_key(p) in think_keys:
            continue
        if not _is_clean_reply(p, a) or _leaks(p, a):
            continue
        d = str(r.get("domain", "other"))
        by_dom.setdefault(d, []).append({"prompt": p, "response": a, "domain": d})

    for items in by_dom.values():
        rng.shuffle(items)

    # Balanced ~8,000 no-think rows (80% of ~10,000 total) preserving chat, QA, grounding & NIAH.
    quotas: List[Tuple[str, int]] = [
        ("multi_turn", 1400),
        ("raft_ans", 1100),
        ("raft_abs", 350),
        ("raft_yesno", 350),
        ("raft_false_premise", 350),
        ("nocontext_abstain", 300),
        ("format_compliance", 250),
        ("parametric_trivia", 200),
        ("identity", 60),
        ("honesty", 100),
        ("calibration", 60),
        ("edit_repair", 200),
        ("gen_writ", 1050),
        ("math", 900),
        ("code", 830),
    ]
    nothink_rows: List[Dict[str, str]] = []
    seen_nt: Set[str] = set()
    for dom, cap in quotas:
        picked = 0
        for r in by_dom.get(dom, []):
            k = _norm_key(r["prompt"])
            if k in seen_nt or k in think_keys:
                continue
            seen_nt.add(k)
            nothink_rows.append(r)
            picked += 1
            if picked >= cap:
                break

    needles = [
        r for r in _load_long_needle(LONG_NEEDLE, max_rows=500)
        if _norm_key(r["prompt"]) not in seen_nt and _norm_key(r["prompt"]) not in think_keys and not _leaks(r["prompt"], r["response"])
    ]
    nothink_rows.extend(needles)

    all_rows = think_rows + nothink_rows
    rng.shuffle(all_rows)
    OUT_HYBRID_V4.parent.mkdir(parents=True, exist_ok=True)
    with OUT_HYBRID_V4.open("w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dom_counts = Counter(r["domain"] for r in all_rows)
    n_tot = len(all_rows)
    n_th = len(think_rows)
    n_nt = len(nothink_rows)
    info = {
        "path": str(OUT_HYBRID_V4),
        "rows": n_tot,
        "think_rows": n_th,
        "nothink_rows": n_nt,
        "think_pct": round(100.0 * n_th / max(1, n_tot), 2),
        "nothink_pct": round(100.0 * n_nt / max(1, n_tot), 2),
        "long_needle_rows": len(needles),
        "prompt_overlap": len(think_keys & {_norm_key(r["prompt"]) for r in nothink_rows}),
        "sha256": _sha256(OUT_HYBRID_V4),
        "size_mb": round(OUT_HYBRID_V4.stat().st_size / (1024 * 1024), 2),
        "domains": dict(sorted(dom_counts.items())),
    }
    print(f"[HYBRID-V4] rows={n_tot} think={n_th} ({info['think_pct']}%) nothink={n_nt} ({info['nothink_pct']}%) needles={len(needles)} overlap={info['prompt_overlap']}")
    return info


def build_ood_val(target_bytes: int = 512 * 1024) -> Dict[str, object]:
    """Sample genuine unseen biomedical/academic OOD text into val_v7_ood.txt."""
    val_bal = (V7_DIR / "val_v7_balanced.txt").read_text(encoding="utf-8", errors="replace")
    bal_set = {_norm_key(ln) for ln in val_bal.splitlines() if len(ln.strip()) >= 24}
    sources: List[Path] = sorted((V7_DIR / "raw_stage2_3").glob("cp_pubmed_*.jsonl.gz"))
    if not sources:
        sources = sorted((V7_DIR / "raw").glob("arxiv-papers-*.json.gz"))
    docs: List[str] = []
    cur = 0
    for src in reversed(sources):
        with gzip.open(src, "rt", encoding="utf-8", errors="replace") as f:
            for idx, line in enumerate(f):
                if idx < 10000:
                    continue
                if idx % 7 != 0:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                txt = str(obj.get("text") or obj.get("abstract") or "").strip()
                if len(txt) < 300 or len(txt) > 2500:
                    continue
                if _norm_key(txt[:160]) in bal_set:
                    continue
                docs.append(txt)
                cur += len(txt.encode("utf-8")) + 2
                if cur >= target_bytes:
                    break
        if cur >= target_bytes:
            break
    assert cur >= 200 * 1024, f"OOD slice too small: {cur} bytes"
    OUT_OOD_VAL.write_text("\n\n".join(docs) + "\n", encoding="utf-8")
    info = {
        "path": str(OUT_OOD_VAL),
        "docs": len(docs),
        "bytes": OUT_OOD_VAL.stat().st_size,
        "sha256": _sha256(OUT_OOD_VAL),
        "source_glob": sources[-1].name if sources else "",
    }
    print(f"[OOD-VAL] docs={len(docs)} bytes={info['bytes']:,} source={info['source_glob']}")
    return info


def build_think_v3(seed: int = 20261605) -> Dict[str, object]:
    """Scrub legacy sft_think_v2.txt into clean, balanced, leak-free sft_think_v3.jsonl."""
    rng = random.Random(seed)
    val_bal = V7_DIR / "val_v7_balanced.txt"
    exact_eval, shing_eval = L._load_eval_leaks(EVAL_DIR)
    for line in val_bal.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if len(s) >= 24:
            exact_eval.add(" ".join(L._norm_words(s)))

    raw = THINK_V2.read_text(encoding="utf-8", errors="replace")
    blocks = raw.split("\n\nUser: ")
    dropped = Counter()
    kept_non_rag: List[Dict[str, str]] = []
    rag_ans: List[Dict[str, str]] = []
    rag_abs: List[Dict[str, str]] = []

    for idx, blk in enumerate(blocks):
        txt = blk if idx == 0 else ("User: " + blk)
        txt = txt.strip()
        if not txt:
            continue
        pos = txt.find("\nAssistant:")
        if pos == -1 or not txt.startswith("User: "):
            dropped["bad_struct"] += 1
            continue
        p = txt[: pos + len("\nAssistant:")] + " "
        a = txt[pos + len("\nAssistant:") :].strip()
        if not _is_clean_reply(p, a):
            dropped["clean_reply"] += 1
            continue
        if p.count("```") % 2 != 0:
            dropped["odd_fences_prompt"] += 1
            continue
        if L.CALC_RE.search(a) or L.CALC_RE.search(p):
            dropped["calc_tags"] += 1
            continue
        if L.FORUM_META_RE.search(a) or L.FORUM_META_RE.search(p):
            dropped["forum_meta"] += 1
            continue
        if L.AI_BOILERPLATE_RE.search(a):
            dropped["ai_bp"] += 1
            continue
        if L._has_mc_leak(p, a):
            dropped["mc_leak"] += 1
            continue
        if L._is_trunc_opener(a):
            dropped["trunc_opener"] += 1
            continue
        if L.CONF_SUFFIX_RE.search(a) and not L.CONF_REQ_RE.search(p):
            dropped["conf_bleed"] += 1
            continue
        if "Question:" in p and "Context:" not in p:
            dropped["orphan_ctx"] += 1
            continue
        if L._is_leak(p + " " + a, exact_eval, shing_eval):
            dropped["leak"] += 1
            continue

        row = {"prompt": p, "response": a, "domain": "think_sft"}
        if "Context:" in p and "Question:" in p:
            if any(m in a.lower() for m in L.ABS_MARKERS):
                rag_abs.append(row)
            else:
                rag_ans.append(row)
        else:
            kept_non_rag.append(row)

    rng.shuffle(rag_abs)
    max_abs = int(len(rag_ans) * 15 / 85) if rag_ans else 0
    kept_rag_abs = rag_abs[:max_abs]
    dropped["rag_abs_cap"] = len(rag_abs) - len(kept_rag_abs)

    all_rows = kept_non_rag + rag_ans + kept_rag_abs
    rng.shuffle(all_rows)
    OUT_THINK_V3.parent.mkdir(parents=True, exist_ok=True)
    with OUT_THINK_V3.open("w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_rag = len(rag_ans) + len(kept_rag_abs)
    ans_pct = round(100.0 * len(rag_ans) / tot_rag, 2) if tot_rag else 100.0
    info = {
        "path": str(OUT_THINK_V3),
        "input_blocks": len(blocks),
        "rows": len(all_rows),
        "non_rag_rows": len(kept_non_rag),
        "rag_ans_rows": len(rag_ans),
        "rag_abs_rows": len(kept_rag_abs),
        "rag_ans_pct": ans_pct,
        "dropped": dict(sorted(dropped.items())),
        "sha256": _sha256(OUT_THINK_V3),
        "size_mb": round(OUT_THINK_V3.stat().st_size / (1024 * 1024), 2),
    }
    print(f"[THINK-V3] rows={len(all_rows)} (non_rag={len(kept_non_rag)} rag_ans={len(rag_ans)} rag_abs={len(kept_rag_abs)} ans={ans_pct}%) dropped={dict(sorted(dropped.items()))}")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Build leak-scrubbed SFT JSONL packs and OOD val slice.")
    ap.add_argument("--think-v3-only", action="store_true", help="Only scrub sft_think_v2.txt -> sft_think_v3.jsonl")
    args = ap.parse_args()
    t0 = time.time()
    if args.think_v3_only:
        t_info = build_think_v3()
        OUT_THINK_V3_MANIFEST.write_text(json.dumps({"think_v3": t_info, "elapsed_sec": round(time.time() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Manifest -> {OUT_THINK_V3_MANIFEST}")
        return 0
    h_info = build_hybrid_v4()
    o_info = build_ood_val()
    OUT_MANIFEST.write_text(json.dumps({"hybrid_v4": h_info, "ood_val": o_info, "elapsed_sec": round(time.time() - t0, 1)}, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Manifest -> {OUT_MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
