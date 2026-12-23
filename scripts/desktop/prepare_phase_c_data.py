#!/usr/bin/env python3
"""Prepare Phase C organic pretraining, official eval splits, RAG pack & SFT data on F:\\shale-data."""
import json
import os
import random
import re
import subprocess
import sys

DATA_DIR = "/mnt/f/shale-data"
RAW_DIR = os.path.join(DATA_DIR, "raw")
MODEL_DIR = os.path.join(DATA_DIR, "models")

URLS = {
    "fw_train.parquet": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet",
    "wt103_train_0.parquet": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/0.parquet",
    "wt103_train_1.parquet": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/1.parquet",
    "wt103_valid.parquet": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/validation/0.parquet",
    "wt103_test.parquet": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/test/0.parquet",
    "tinystories_0.parquet": "https://huggingface.co/api/datasets/roneneldan/TinyStories/parquet/default/train/0.parquet",
    "dolly15k.jsonl": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
    "smoltalk_ec.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk/parquet/everyday-conversations/train/0.parquet",
}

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
          .replace("\u2026", "...").replace("\u00a0", " "))
    # Keep printable ASCII + common UTF-8, collapse excessive blank lines
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def download_all():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    for name, url in URLS.items():
        dst = os.path.join(RAW_DIR, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 100_000:
            print(f"[CACHE] {name}: {os.path.getsize(dst)/1e6:.2f} MB", flush=True)
            continue
        tmp = dst + ".tmp"
        print(f"[DL]    {name} ...", flush=True)
        rc = subprocess.call(["curl", "-fL", "--retry", "4", "-C", "-", "-sS", "-o", tmp, url])
        if rc != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) < 10_000:
            raise RuntimeError(f"Download failed for {name} from {url} (rc={rc})")
        os.replace(tmp, dst)
        print(f"[DONE]  {name}: {os.path.getsize(dst)/1e6:.2f} MB", flush=True)

def build_wikitext_split(pq_paths, out_path=None):
    import pyarrow.parquet as pq
    lines = []
    docs = []
    cur = []
    for p in pq_paths:
        tbl = pq.read_table(p, columns=["text"])
        for t in tbl.column("text").to_pylist():
            t = t or ""
            lines.append(t)
            st = t.strip()
            if st.startswith("= ") and st.endswith(" =") and not st.startswith("= ="):
                if cur:
                    doc = norm_text("\n".join(cur))
                    if len(doc) >= 400 and not GEO_STUB_RE.search(doc[:350]):
                        docs.append(doc)
                    cur = []
            cur.append(t)
    if cur:
        doc = norm_text("\n".join(cur))
        if len(doc) >= 400 and not GEO_STUB_RE.search(doc[:350]):
            docs.append(doc)
    if out_path:
        raw_txt = norm_text("\n".join(lines))
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(raw_txt + "\n")
        print(f"[WT]    Wrote {out_path}: {len(raw_txt)/1e6:.2f} MB", flush=True)
    return docs

def main():
    download_all()
    import pyarrow.parquet as pq

    rng = random.Random(42)

    # 1. Official WikiText-103 validation & test splits
    build_wikitext_split([os.path.join(RAW_DIR, "wt103_valid.parquet")], os.path.join(DATA_DIR, "wikitext103_valid.txt"))
    build_wikitext_split([os.path.join(RAW_DIR, "wt103_test.parquet")], os.path.join(DATA_DIR, "wikitext103_test.txt"))

    # 2. WikiText-103 train docs (geo-stub purged) + RAG pack
    wt_docs = build_wikitext_split([
        os.path.join(RAW_DIR, "wt103_train_0.parquet"),
        os.path.join(RAW_DIR, "wt103_train_1.parquet"),
    ])
    print(f"[WT]    Parsed {len(wt_docs)} clean WikiText-103 train docs", flush=True)
    rng.shuffle(wt_docs)

    wt_valid_docs = wt_docs[:120]
    wt_train_docs = wt_docs[120:]

    # Build ~2 MB clean factual RAG pack from WikiText-103 train paragraphs
    rag_lines = []
    rag_bytes = 0
    for doc in wt_train_docs[:4000]:
        for para in doc.split("\n\n"):
            p = re.sub(r"\s+", " ", para).strip()
            if p.startswith("=") or len(p) < 120 or len(p) > 420:
                continue
            if GEO_STUB_RE.search(p):
                continue
            rag_lines.append(p)
            rag_bytes += len(p) + 1
            if rag_bytes >= 2 * 1024 * 1024:
                break
        if rag_bytes >= 2 * 1024 * 1024:
            break
    rag_path = os.path.join(DATA_DIR, "rag_wiki.txt")
    with open(rag_path, "w", encoding="utf-8", newline="\n") as f:
        for ln in rag_lines:
            f.write(ln + "\n")
    print(f"[RAG]   Wrote {rag_path}: {len(rag_lines)} passages ({rag_bytes/1e6:.2f} MB)", flush=True)

    # Cap WikiText-103 contribution to ~110 MB (~13% of 850 MB)
    wt_keep = []
    wt_bytes = 0
    wt_cap = 110 * 1024 * 1024
    for d in wt_train_docs:
        b = len(d.encode("utf-8"))
        if wt_bytes + b > wt_cap:
            break
        wt_keep.append(d)
        wt_bytes += b

    # 3. TinyStories (~42 MB, ~5% of 850 MB) for narrative fluency & StoryCloze
    ts_tbl = pq.read_table(os.path.join(RAW_DIR, "tinystories_0.parquet"), columns=["text"])
    ts_docs = []
    ts_bytes = 0
    ts_cap = 42 * 1024 * 1024
    for t in ts_tbl.column("text").to_pylist():
        d = norm_text(t or "")
        if len(d) < 150:
            continue
        ts_docs.append(d)
        ts_bytes += len(d.encode("utf-8"))
        if ts_bytes >= ts_cap:
            break
    print(f"[TS]    Kept {len(ts_docs)} TinyStories docs ({ts_bytes/1e6:.2f} MB)", flush=True)

    # 4. FineWeb-Edu (int_score >= 3, ~698 MB train + ~384 KB strictly disjoint valid)
    fw_pf = pq.ParquetFile(os.path.join(RAW_DIR, "fw_train.parquet"))
    cols = ["text"]
    if "int_score" in fw_pf.schema_arrow.names:
        cols.append("int_score")
    fw_valid_docs = []
    fw_valid_bytes = 0
    fw_train_docs = []
    fw_train_bytes = 0
    fw_cap = 698 * 1024 * 1024
    has_score = ("int_score" in cols)
    print(f"[FW]    Streaming FineWeb-Edu (has_int_score={has_score}, row_groups={fw_pf.num_row_groups})...", flush=True)
    for rg in range(fw_pf.num_row_groups):
        tbl = fw_pf.read_row_group(rg, columns=cols)
        texts = tbl.column("text").to_pylist()
        scores = tbl.column("int_score").to_pylist() if has_score else [3] * len(texts)
        for t, sc in zip(texts, scores):
            if sc is None or sc < 3:
                continue
            d = norm_text(t or "")
            if len(d) < 400 or len(d) > 25000:
                continue
            if GEO_STUB_RE.search(d[:350]):
                continue
            b = len(d.encode("utf-8"))
            if fw_valid_bytes < 384 * 1024:
                fw_valid_docs.append(d)
                fw_valid_bytes += b
            else:
                fw_train_docs.append(d)
                fw_train_bytes += b
                if fw_train_bytes >= fw_cap:
                    break
        if fw_train_bytes >= fw_cap:
            break
    print(f"[FW]    Kept {len(fw_train_docs)} train docs ({fw_train_bytes/1e6:.2f} MB) + {len(fw_valid_docs)} valid docs ({fw_valid_bytes/1e3:.1f} KB)", flush=True)

    # 5. Write strictly disjoint organic_valid.txt (~512 KB)
    val_docs = fw_valid_docs[:]
    vb = fw_valid_bytes
    for d in wt_valid_docs:
        val_docs.append(d)
        vb += len(d.encode("utf-8"))
        if vb >= 520 * 1024:
            break
    rng.shuffle(val_docs)
    val_path = os.path.join(DATA_DIR, "organic_valid.txt")
    with open(val_path, "w", encoding="utf-8", newline="\n") as f:
        for d in val_docs:
            f.write(d + "\n<|endoftext|>\n")
    print(f"[VALID] Wrote {val_path}: {os.path.getsize(val_path)/1e3:.1f} KB ({len(val_docs)} docs)", flush=True)

    # 6. Shuffle & write pretrain_v5.txt (~850 MB total)
    all_train = fw_train_docs + wt_keep + ts_docs
    rng.shuffle(all_train)
    pt_path = os.path.join(DATA_DIR, "pretrain_v5.txt")
    with open(pt_path, "w", encoding="utf-8", newline="\n") as f:
        for d in all_train:
            f.write(d + "\n<|endoftext|>\n")
    print(f"[PT]    Wrote {pt_path}: {os.path.getsize(pt_path)/1e6:.2f} MB ({len(all_train)} docs)", flush=True)

    # 7. Build sft_v5.txt (~18K clean human + curated + 15% organic replay)
    sft_blocks = []

    curated = [
        ("Who are you?", "I am Shale, a compact language model trained from scratch on a custom C and Vulkan engine."),
        ("What can you help me with?", "I can explain concepts, answer general knowledge questions, summarize text, and write short stories or clear prose."),
        ("Hello!", "Hello! How can I help you today?"),
        ("Hi there, how are you?", "Hi! I am doing well and ready to help. What would you like to talk about?"),
        ("Thank you for your help.", "You are welcome! Let me know if there is anything else you need."),
        ("Can you explain what gravity is?", "Gravity is the force that attracts objects with mass toward one another. It keeps planets in orbit around the Sun and holds us on Earth."),
        ("Why is the sky blue?", "Sunlight contains all colors, and molecules in Earth's atmosphere scatter shorter blue wavelengths more strongly than longer red wavelengths, making the sky look blue during the day."),
        ("How do plants make food?", "Plants use photosynthesis. They absorb sunlight with chlorophyll in their leaves and combine carbon dioxide and water to produce sugar and oxygen."),
    ]
    for _ in range(16):
        for q, a in curated:
            sft_blocks.append(f"User: {q}\nAssistant: {a}")

    # Dolly-15k
    dolly_cnt = 0
    with open(os.path.join(RAW_DIR, "dolly15k.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            inst = norm_text(obj.get("instruction", ""))
            ctx = norm_text(obj.get("context", ""))
            resp = norm_text(obj.get("response", ""))
            if not inst or not resp or len(resp) < 12:
                continue
            user = f"{inst}\nContext: {ctx}" if ctx else inst
            blk = f"User: {user}\nAssistant: {resp}"
            if len(blk) <= 1600:
                sft_blocks.append(blk)
                dolly_cnt += 1

    # SmolTalk everyday-conversations
    smol_cnt = 0
    sm_tbl = pq.read_table(os.path.join(RAW_DIR, "smoltalk_ec.parquet"), columns=["messages"])
    for msgs in sm_tbl.column("messages").to_pylist():
        if not msgs or len(msgs) < 2:
            continue
        turns = []
        for m in msgs:
            role = m.get("role", "")
            content = norm_text(m.get("content", ""))
            if not content:
                continue
            if role == "user":
                turns.append(f"User: {content}")
            elif role == "assistant":
                turns.append(f"Assistant: {content}")
        if len(turns) >= 2 and "Assistant:" in turns[-1]:
            blk = "\n".join(turns)
            if len(blk) <= 1600:
                sft_blocks.append(blk)
                smol_cnt += 1

    # ~15% organic continuation replay (prevents catastrophic forgetting during SFT)
    replay_target = max(1500, int(len(sft_blocks) * 0.18))
    replay_cnt = 0
    for d in fw_train_docs[:replay_target * 2]:
        sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", d).strip())
        if len(sents) < 4:
            continue
        p = " ".join(sents[:2])
        a = " ".join(sents[2:5])
        if 40 <= len(p) <= 350 and 60 <= len(a) <= 750:
            blk = f"User: Continue the following passage:\n{p}\nAssistant: {a}"
            if len(blk) <= 1400:
                sft_blocks.append(blk)
                replay_cnt += 1
                if replay_cnt >= replay_target:
                    break

    rng.shuffle(sft_blocks)
    sft_path = os.path.join(DATA_DIR, "sft_v5.txt")
    with open(sft_path, "w", encoding="utf-8", newline="\n") as f:
        for blk in sft_blocks:
            f.write(blk + "\n\n")
    print(f"[SFT]   Wrote {sft_path}: {len(sft_blocks)} blocks (dolly={dolly_cnt}, smoltalk={smol_cnt}, replay={replay_cnt}, {os.path.getsize(sft_path)/1e6:.2f} MB)", flush=True)
    print("[ALL DONE] Phase C corpus ready on F:\\shale-data\\", flush=True)

if __name__ == "__main__":
    main()
