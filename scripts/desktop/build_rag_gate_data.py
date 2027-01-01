#!/usr/bin/env python3
"""Assemble zero-leak TSV training data for Shale's pure-C .silgate RAG router.

Output TSV columns (UTF-8, no header):
    y_rag\ty_ctx\ttext
where:
    (1,  0) = standalone factual / knowledge / idiom / entity query (trigger RAG, no rewrite)
    (1,  1) = context-dependent follow-up factual query (trigger RAG, anchor to prior topic)
    (0, -1) = non-factual banter / identity / memory / creative / playful / math / code (skip RAG)

This script performs ONLY data assembly and zero-leak eval collision filtering.
All model training and inference run in 100% pure ISO C99 (`shale --train-rag-gate`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.rag_gate_seeds import (  # noqa: E402
    BANTER_BASE, ENTITY_TEMPLATES, FOLLOWUP_TEMPLATES,
    IDENTITY_BASE, IDIOM_TEMPLATES, MEMORY_META_BASE, PLAYFUL_ADVICE_BASE,
)

WORD_RE = re.compile(r"[a-z0-9']+")
PRONOUN_IN_Q_RE = re.compile(r"\b(?:i|me|my|you|your|we|our)\b", re.IGNORECASE)
Q_EXTRACT_RE = re.compile(r"(?:^|\n)Question:\s*([^\n]+)", re.IGNORECASE)
USER_TURN_RE = re.compile(r"(?:^|\n)User:\s*([^\n]+)")
HDR_RE = re.compile(r"^\[[^|\]]+\|\s*([^\]—]+?)(?:\s*—[^\]]*)?\]")
CREATIVE_PFX = re.compile(
    r"^\s*(?:write|compose|draft|create|invent|make up|tell me a|pick|choose|suggest|give me a fun|hi\b|hello\b|hey\b|thanks\b)",
    re.IGNORECASE,
)


def norm_text(s: str) -> str:
    return " ".join(WORD_RE.findall((s or "").lower()))


def word_shingles(norm: str, n: int = 5) -> Set[Tuple[str, ...]]:
    ws = norm.split()
    if len(ws) < n:
        return set()
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


class LeakGuard:
    """Rejects any utterance overlapping eval datasets or scripts/eval probes.

    Builds exact, 5-gram, dynamic 1-4-gram entity, and inverted-index Jaccard
    structures purely from the loaded eval files (zero hardcoded entity lists).
    """

    def __init__(self, eval_root: Path, scripts_eval_root: Path) -> None:
        self.exact: Set[str] = set()
        self.shingles: Set[Tuple[str, ...]] = set()
        self.eval_ngrams: Set[str] = set()
        self.tok_sets: List[Set[str]] = []
        self.inv: dict[str, List[int]] = {}
        seen_sets: Set[frozenset[str]] = set()

        def add_str(raw: str) -> None:
            nt = norm_text(raw)
            if not nt:
                return
            self.exact.add(nt)
            ws_list = nt.split()
            if len(ws_list) >= 5:
                for i in range(len(ws_list) - 4):
                    self.shingles.add(tuple(ws_list[i : i + 5]))
            # Dynamically capture 1-4-word n-grams containing digits, capitals in raw, or >=2 words
            raw_ws = re.findall(r"[A-Za-z0-9']+", raw or "")
            for n in range(1, min(5, len(raw_ws) + 1)):
                for i in range(len(raw_ws) - n + 1):
                    chunk = raw_ws[i : i + n]
                    if n >= 2 or any(ch.isdigit() for ch in chunk[0]) or (i > 0 and chunk[0][:1].isupper()):
                        self.eval_ngrams.add(" ".join(c.lower() for c in chunk))
            ts = set(ws_list)
            if len(ts) >= 3:
                fts = frozenset(ts)
                if fts not in seen_sets:
                    seen_sets.add(fts)
                    idx = len(self.tok_sets)
                    self.tok_sets.append(ts)
                    for tok in ts:
                        self.inv.setdefault(tok, []).append(idx)

        if eval_root.exists():
            for p in eval_root.rglob("*.jsonl"):
                if "results" in p.parts:
                    continue
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for ln in f:
                        try:
                            obj = json.loads(ln)
                        except json.JSONDecodeError:
                            continue
                        for k in ("query", "question", "prompt", "input"):
                            v = obj.get(k)
                            if isinstance(v, str):
                                add_str(v)
                        for m in obj.get("turns") or []:
                            if isinstance(m, str):
                                add_str(m)
        if scripts_eval_root.exists():
            q_lit = re.compile(r'"([^"\n]{6,140})"')
            for p in scripts_eval_root.rglob("*.py"):
                if p.name.startswith("test_"):
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for m in q_lit.findall(txt):
                    if " " in m and not m.startswith(("/", "\\", "http")):
                        add_str(m)
        # Drop ultra-common words from inverted index for O(1) amortized Jaccard checks
        self.inv = {k: v for k, v in self.inv.items() if len(v) <= 500}

    def is_blocked(self, text: str) -> bool:
        nt = norm_text(text)
        if not nt or len(nt) < 2:
            return True
        if nt in self.exact:
            return True
        if word_shingles(nt, 5) & self.shingles:
            return True
        ws = set(nt.split())
        if len(ws) >= 3:
            cands: dict[int, int] = {}
            for tok in ws:
                post = self.inv.get(tok)
                if not post:
                    continue
                for idx in post:
                    cands[idx] = cands.get(idx, 0) + 1
            for idx, inter in cands.items():
                if inter < 2:
                    continue
                ts = self.tok_sets[idx]
                if inter / (len(ws) + len(ts) - inter) >= 0.70:
                    return True
        return False

    def is_blocked_entity(self, title: str) -> bool:
        nt = norm_text(title)
        return (not nt) or (nt in self.eval_ngrams) or self.is_blocked(nt)


def clean_one_line(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").replace("\t", " ")).strip()
    if s.startswith("User:"):
        s = s[5:].strip()
    if s.endswith("Assistant:"):
        s = s[:-10].strip()
    return s[:260]


def augment_surface_style(text: str, rng: random.Random) -> str:
    """Symmetrically strip trailing punct & lowercase ~45% of rows across all classes."""
    t = text.strip()
    if not t:
        return t
    if rng.random() < 0.45:
        t = t.lower().rstrip("?!. ")
    else:
        if t[0].islower():
            t = t[0].upper() + t[1:]
        if t[-1] not in "?!.":
            first = t.split(" ", 1)[0].lower()
            if first in ("who", "what", "when", "where", "why", "how", "which", "is", "are", "was", "were", "do", "does", "did", "can", "could", "should", "would"):
                t += "?"
            else:
                t += "."
    return t


def expand_variants(base: List[str], target: int, rng: random.Random,
                    prefixes: Tuple[str, ...], suffixes: Tuple[str, ...]) -> List[str]:
    out = list(base)
    attempts = 0
    while len(out) < target and attempts < target * 10:
        attempts += 1
        q = rng.choice(base).strip()
        p = rng.choice(prefixes)
        s = rng.choice(suffixes)
        cand = f"{p}{q}{s}".strip()
        out.append(cand)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/mnt/f/shale-data")
    ap.add_argument("--repo-root", default="/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale")
    ap.add_argument("--out", default="/mnt/f/shale-data/embedder/rag_gate_train_v1.tsv")
    ap.add_argument("--seed", type=int, default=20261830)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root = Path(args.data_root)
    repo = Path(args.repo_root)
    guard = LeakGuard(root / "evals", repo / "scripts" / "eval")

    rows: List[Tuple[int, int, str]] = []
    seen: Set[str] = set()
    counts = {"rag_pairs": 0, "rag_pronoun_title": 0, "rag_sft_qa": 0, "rag_idiom": 0, "rag_entity": 0,
              "ctx_coqa": 0, "ctx_templates": 0, "skip_identity": 0, "skip_creative": 0,
              "skip_casual": 0, "skip_meta": 0, "skip_math_code": 0}
    dropped_leaks = 0

    def try_add(y0: int, y1: int, raw: str, bucket: str, allow_dup: bool = False) -> bool:
        nonlocal dropped_leaks
        t = clean_one_line(raw)
        nt = norm_text(t)
        if not nt or (not allow_dup and nt in seen):
            return False
        if guard.is_blocked(t):
            dropped_leaks += 1
            return False
        seen.add(nt)
        rows.append((y0, y1, augment_surface_style(t, rng)))
        counts[bucket] += 1
        return True

    # 1a. Standalone factual queries (+ pronoun-in-title slice) from pairs_v2.jsonl
    pairs_cand: List[str] = []
    pron_cand: List[str] = []
    pairs_path = root / "embedder" / "pairs_v2.jsonl"
    if pairs_path.exists():
        with pairs_path.open("r", encoding="utf-8", errors="ignore") as f:
            for i, ln in enumerate(f):
                if i % 7 != 0 and len(pron_cand) >= 4000:
                    continue
                try:
                    d = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                q = d.get("query") or d.get("q") or ""
                if not isinstance(q, str) or not (4 <= len(q) <= 180):
                    continue
                if i % 7 == 0 and len(pairs_cand) < 12000:
                    pairs_cand.append(q)
                if len(pron_cand) < 4000 and PRONOUN_IN_Q_RE.search(q):
                    pron_cand.append(q)
                if len(pairs_cand) >= 12000 and len(pron_cand) >= 4000:
                    break
    rng.shuffle(pairs_cand)
    rng.shuffle(pron_cand)
    for q in pairs_cand:
        if counts["rag_pairs"] >= 2600:
            break
        try_add(1, 0, q, "rag_pairs")
    for q in pron_cand:
        if counts["rag_pronoun_title"] >= 350:
            break
        try_add(1, 0, q, "rag_pronoun_title")

    # 1b. Read SFT pools once for factual QA, CoQA follow-ups, identity, creative, math/code
    sft_qa, coqa_fu, sft_id, sft_cre, sft_cas, sft_mc = [], [], [], [], [], []
    with (root / "v7" / "sft" / "sft_v7_balanced_v12.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            d = json.loads(ln)
            dom = d.get("domain", "")
            pr = d.get("prompt", "")
            if dom in ("squad_multidoc_qa", "raft_ans", "sciq_sft", "open_ctx_summary", "parametric_trivia"):
                m = Q_EXTRACT_RE.search(pr)
                q = m.group(1) if m else pr.split("Options:")[0]
                sft_qa.append(q)
            elif dom == "multi_turn":
                us = USER_TURN_RE.findall(pr)
                for u in us:
                    coqa_fu.append(u)
            elif dom in ("identity", "identity_followup"):
                sft_id.append(pr)
            elif dom == "creative_casual":
                sft_cre.append(pr)
            elif dom == "casual_multiturn":
                us = USER_TURN_RE.findall(pr)
                sft_cas.append(us[-1] if us else pr)
            elif dom == "gen_writ" and CREATIVE_PFX.search(pr.replace("User:", "", 1)):
                sft_cre.append(pr)
            elif dom in ("math", "code") and len(pr) <= 200:
                sft_mc.append(pr)

    for lst in (sft_qa, coqa_fu, sft_id, sft_cre, sft_cas, sft_mc):
        rng.shuffle(lst)
    for q in sft_qa:
        if counts["rag_sft_qa"] >= 1000:
            break
        try_add(1, 0, q, "rag_sft_qa")

    # 1c. Wiktionary idioms/definitions (non-eval)
    idiom_phrases: List[str] = []
    wik_path = root / "rag_wiktionary_idioms.txt"
    if wik_path.exists():
        with wik_path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                m = HDR_RE.match(ln)
                if m:
                    ph = m.group(1).strip()
                    if 2 <= len(ph.split()) <= 6 and not guard.is_blocked_entity(ph):
                        idiom_phrases.append(ph)
    rng.shuffle(idiom_phrases)
    for ph in idiom_phrases:
        if counts["rag_idiom"] >= 500:
            break
        try_add(1, 0, rng.choice(IDIOM_TEMPLATES).format(p=ph), "rag_idiom")

    # 1d. Digit-bearing Wikipedia entity queries (sequels, numbers, models)
    ent_titles: List[str] = []
    wiki_path = root / "rag_wiki_2026.txt"
    if wiki_path.exists():
        with wiki_path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                m = HDR_RE.match(ln)
                if m:
                    t = m.group(1).strip()
                    if 1 <= len(t.split()) <= 4 and any(ch.isdigit() for ch in t) and not guard.is_blocked_entity(t):
                        ent_titles.append(t)
                if len(ent_titles) >= 8000:
                    break
    rng.shuffle(ent_titles)
    for t in ent_titles:
        if counts["rag_entity"] >= 500:
            break
        try_add(1, 0, rng.choice(ENTITY_TEMPLATES).format(t=t), "rag_entity")

    # 2. Context-dependent factual follow-ups (CoQA train turn 2+ + diverse phrasings)
    for q in coqa_fu:
        if counts["ctx_coqa"] >= 2300:
            break
        if len(norm_text(q).split()) <= 16:
            try_add(-1, 1, q, "ctx_coqa")
    fu_expanded = expand_variants(
        FOLLOWUP_TEMPLATES, 260, rng,
        ("", "and ", "wait, ", "also, ", "okay but ", "quick follow-up: "),
        ("", " please", " right now", " briefly", " in short"),
    )
    for q in fu_expanded:
        if counts["ctx_templates"] >= 200:
            break
        try_add(1, 1, q, "ctx_templates", allow_dup=True)

    # 3. Skip-RAG non-factual slices (balanced, zero eval overlaps)
    orpo_path = root / "v7" / "orpo_v7_v9.jsonl"
    if orpo_path.exists():
        with orpo_path.open("r", encoding="utf-8") as f:
            for ln in f:
                d = json.loads(ln)
                src = d.get("source", "")
                pr = d.get("prompt", "")
                if src == "orpo_v9_identity_followup":
                    sft_id.append(pr)
                elif src == "orpo_v9_creative_no_refuse":
                    sft_cre.append(pr)
                elif src == "orpo_v9_casual_anti_echo":
                    us = USER_TURN_RE.findall(pr)
                    sft_cas.append(us[-1] if us else pr)

    id_pool = expand_variants(
        IDENTITY_BASE + sft_id, 500, rng,
        ("", "hey ", "wait ", "btw ", "curious, ", "honestly ", "tell me "),
        ("", " please", " honestly", " in short", " for real"),
    )
    meta_pool = expand_variants(
        MEMORY_META_BASE, 500, rng,
        ("", "hey ", "wait ", "quick question, ", "can you tell me ", "just checking, ", "remind me "),
        ("", " please", " in this chat", " right now", " again", " earlier"),
    )
    cas_pool = expand_variants(
        BANTER_BASE + sft_cas, 900, rng,
        ("", "hey ", "oh ", "well ", "nah ", "yeah ", "wait ", "bro ", "lol "),
        ("", " tbh", " tho", " rn", " lol", " haha", " fr"),
    )
    rng.shuffle(id_pool)
    rng.shuffle(meta_pool)
    rng.shuffle(cas_pool)

    for q in id_pool:
        if counts["skip_identity"] >= 350:
            break
        try_add(0, -1, q, "skip_identity", allow_dup=True)
    for q in meta_pool:
        if counts["skip_meta"] >= 350:
            break
        try_add(0, -1, q, "skip_meta", allow_dup=True)
    for q in PLAYFUL_ADVICE_BASE + sft_cre:
        if counts["skip_creative"] >= 800:
            break
        try_add(0, -1, q, "skip_creative")
    for q in cas_pool:
        if counts["skip_casual"] >= 650:
            break
        try_add(0, -1, q, "skip_casual", allow_dup=True)
    for q in sft_mc:
        if counts["skip_math_code"] >= 300:
            break
        try_add(0, -1, q, "skip_math_code")

    rng.shuffle(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for y0, y1, text in rows:
            f.write(f"{y0}\t{y1}\t{text}\n")

    n_rag0 = sum(1 for r in rows if r[0] == 1 and r[1] == 0)
    n_rag1 = sum(1 for r in rows if r[0] == 1 and r[1] == 1)
    n_skip = sum(1 for r in rows if r[0] == 0)
    print(f"[GATE-DATA] Wrote {len(rows)} rows -> {out_path}")
    print(f"  classes: (1,0)={n_rag0} (1,1)={n_rag1} (0,-1)={n_skip} | dropped_leaks={dropped_leaks}")
    print(f"  buckets: {counts}")
    # Final post-write zero-leak assertion
    leaks_after = sum(1 for _, _, t in rows if guard.is_blocked(t))
    print(f"  eval_collisions={leaks_after}")
    return 0 if leaks_after == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
