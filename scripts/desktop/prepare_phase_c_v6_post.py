#!/usr/bin/env python3
"""Prepare rich S=1024 SFT + ORPO preference datasets for Shale-125M v6 on F:\\shale-data."""
import json
import os
import random
import re
import subprocess
import sys

DATA_DIR = "/mnt/f/shale-data"
RAW_DIR = os.path.join(DATA_DIR, "raw")
PYDEPS = os.path.join(DATA_DIR, ".pydeps")
if os.path.isdir(PYDEPS) and PYDEPS not in sys.path:
    sys.path.insert(0, PYDEPS)

UF_URL = (
    "https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized/"
    "resolve/main/data/train_prefs-00000-of-00001.parquet"
)
UF_PATH = os.path.join(RAW_DIR, "ultrafeedback_train_prefs.parquet")

GEO_STUB_RE = re.compile(
    r"\b(is a commune in|is a municipality in|is a village in|is a town in|is a census-designated place in|"
    r"is an unincorporated community in|is a hamlet in|is a civil parish in|is a barangay in|"
    r"is a district in the|is a populated place in|is a ghost town in)\b",
    re.IGNORECASE,
)


def norm_text(s: str) -> str:
    if not s:
        return ""
    s = (s.replace("\r\n", "\n").replace("\r", "\n")
          .replace("\u201c", '"').replace("\u201d", '"')
          .replace("\u2018", "'").replace("\u2019", "'")
          .replace("\u2014", " - ").replace("\u2013", "-")
          .replace("\u00a0", " "))
    # Collapse triple+ blank lines so "\n\n" stays a clean block delimiter
    s = re.sub(r"\n{2,}", "\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def msg_text(msgs, want_role):
    if msgs is None:
        return ""
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == want_role:
            return norm_text(str(m.get("content", "")))
    return ""


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    if not os.path.exists(UF_PATH) or os.path.getsize(UF_PATH) < 100_000_000:
        print(f"[DL] Downloading UltraFeedback train_prefs -> {UF_PATH} ...", flush=True)
        subprocess.check_call(["curl", "-fL", "--retry", "3", "-o", UF_PATH, UF_URL])
    print(f"[DL] Ready: {UF_PATH} ({os.path.getsize(UF_PATH)/(1024*1024):.1f} MB)", flush=True)

    import pyarrow.parquet as pq

    rng = random.Random(2026)

    # 1. Load UltraFeedback preference pairs
    print("[UF] Reading parquet...", flush=True)
    pf = pq.read_table(UF_PATH)
    cols = set(pf.column_names)
    prompts = pf["prompt"].to_pylist() if "prompt" in cols else [None] * pf.num_rows
    chosens = pf["chosen"].to_pylist()
    rejecteds = pf["rejected"].to_pylist()
    sc_w = pf["score_chosen"].to_pylist() if "score_chosen" in cols else [None] * pf.num_rows
    sc_l = pf["score_rejected"].to_pylist() if "score_rejected" in cols else [None] * pf.num_rows

    orpo_pairs = []
    uf_sft = []
    for i in range(pf.num_rows):
        p = norm_text(str(prompts[i] or ""))
        if not p:
            p = msg_text(chosens[i], "user")
        cw = msg_text(chosens[i], "assistant")
        cl = msg_text(rejecteds[i], "assistant")
        if not p or not cw or not cl:
            continue
        if len(p) < 12 or len(p) > 1000 or len(cw) < 40 or len(cw) > 2200:
            continue
        if any(bad in cw for bad in (
            "As an AI", "As a language model", "I'm sorry, I cannot", "I cannot assist",
            "may not be meaningful", "I'm here to help"
        )) or ("```" in cw and len(cw) > 1400):
            continue
        if "\nChosen:" in p or "\nRejected:" in p or "\nAssistant:" in p:
            continue
        if "\nRejected:" in cw or "\nChosen:" in cl:
            continue
        uf_sft.append(f"User: {p}\nAssistant: {cw}")
        if cw == cl or len(cl) < 20 or len(cl) > 2200:
            continue
        if len(p) + max(len(cw), len(cl)) > 3000:
            continue
        sw = sc_w[i]
        sl = sc_l[i]
        if sw is not None and sl is not None and float(sw) < float(sl) + 0.5:
            continue
        orpo_pairs.append((float(sw or 0.0) - float(sl or 0.0), f"User: {p}\nChosen: {cw}\nRejected: {cl}"))

    # Prioritize highest score margin pairs, cap at 20K for focused ORPO alignment
    orpo_pairs.sort(key=lambda x: x[0], reverse=True)
    top_orpo = [x[1] for x in orpo_pairs[:20000]]
    rng.shuffle(top_orpo)
    orpo_out = os.path.join(DATA_DIR, "orpo_v6.txt")
    with open(orpo_out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(top_orpo) + "\n")
    print(f"[ORPO] Wrote {len(top_orpo)} pairs -> {orpo_out} ({os.path.getsize(orpo_out)/(1024*1024):.2f} MB)", flush=True)

    # 2. Build rich SFT mix: UltraFeedback chosen + existing sft_v6.txt (Dolly + SmolTalk + RAG + replay)
    rng.shuffle(uf_sft)
    uf_keep = uf_sft[:20000]

    sft_v6_path = os.path.join(DATA_DIR, "sft_v6.txt")
    existing_blocks = []
    if os.path.exists(sft_v6_path):
        with open(sft_v6_path, "r", encoding="utf-8", errors="ignore") as f:
            existing_blocks = [b.strip() for b in f.read().split("\n\n") if b.strip()]
    rng.shuffle(existing_blocks)
    keep_existing = existing_blocks[:32000]

    # Add extra clean organic replay paragraphs from pretrain_v6.txt tail (avoid overlap with first 120 WT docs)
    replay_blocks = []
    pt_path = os.path.join(DATA_DIR, "pretrain_v6.txt")
    if os.path.exists(pt_path):
        sz = os.path.getsize(pt_path)
        with open(pt_path, "r", encoding="utf-8", errors="ignore") as f:
            f.seek(max(0, sz // 3))
            chunk = f.read(6_000_000)
        docs = [d.strip() for d in chunk.split("\n\n") if len(d.strip()) > 200 and not GEO_STUB_RE.search(d)]
        rng.shuffle(docs)
        for d in docs[:3500]:
            d = norm_text(d[:1600])
            if len(d) >= 180:
                sp = d.find(". ")
                if 30 <= sp <= 300:
                    replay_blocks.append(f"User: Continue this text naturally.\nAssistant: {d}")
    print(f"[SFT] Components: uf_chosen={len(uf_keep)}, sft_v6={len(keep_existing)}, replay={len(replay_blocks)}", flush=True)

    all_sft = uf_keep + keep_existing + replay_blocks
    rng.shuffle(all_sft)
    sft_out = os.path.join(DATA_DIR, "sft_v6_rich.txt")
    with open(sft_out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(all_sft) + "\n")
    print(f"[SFT] Wrote {len(all_sft)} blocks -> {sft_out} ({os.path.getsize(sft_out)/(1024*1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
