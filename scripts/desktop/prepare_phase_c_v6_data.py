#!/usr/bin/env python3
"""Prepare Phase C v6 (~6.0 GB unique organic corpus + RAG-aware SFT) on F:\\shale-data."""
import json
import os
import random
import re
import subprocess
import sys

DATA_DIR = "/mnt/f/shale-data"
RAW_DIR = os.path.join(DATA_DIR, "raw")
MODEL_DIR = os.path.join(DATA_DIR, "models")

REQUIRED_URLS = {
    "fw_train_0.parquet": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet",
    "fw_train_1.parquet": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/001_00000.parquet",
    "fw_train_2.parquet": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/002_00000.parquet",
    "fw_train_3.parquet": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/003_00000.parquet",
    "wt103_train_0.parquet": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/0.parquet",
    "wt103_train_1.parquet": "https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-103-raw-v1/train/1.parquet",
    "tinystories_0.parquet": "https://huggingface.co/api/datasets/roneneldan/TinyStories/parquet/default/train/0.parquet",
    "dolly15k.jsonl": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
    "smoltalk_ec.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk/parquet/everyday-conversations/train/0.parquet",
}

OPTIONAL_URLS = {
    "smoltalk_sum.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk/parquet/smol-summarize/train/0.parquet",
    "smoltalk_rew.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk/parquet/smol-rewrite/train/0.parquet",
    "smoltalk_con.parquet": "https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk/parquet/smol-constraints/train/0.parquet",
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
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def ensure_file(name, url, required=True):
    # Reuse legacy fw_train.parquet for shard 0 if present
    dst = os.path.join(RAW_DIR, name)
    if name == "fw_train_0.parquet":
        legacy = os.path.join(RAW_DIR, "fw_train.parquet")
        if os.path.exists(legacy) and os.path.getsize(legacy) > 100_000_000:
            print(f"[CACHE] Reusing {legacy} ({os.path.getsize(legacy)/1e6:.2f} MB) for shard 0", flush=True)
            return legacy
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000:
        print(f"[CACHE] {name}: {os.path.getsize(dst)/1e6:.2f} MB", flush=True)
        return dst
    tmp = dst + ".tmp"
    print(f"[DL]    {name} ...", flush=True)
    rc = subprocess.call(["curl", "-fL", "--retry", "4", "-C", "-", "-sS", "-o", tmp, url])
    if rc != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) < 10_000:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        if required:
            raise RuntimeError(f"Download failed for {name} from {url} (rc={rc})")
        print(f"[SKIP]  Optional {name} unavailable (rc={rc})", flush=True)
        return None
    os.replace(tmp, dst)
    print(f"[DONE]  {name}: {os.path.getsize(dst)/1e6:.2f} MB", flush=True)
    return dst

def parse_wikitext_docs(pq_paths):
    import pyarrow.parquet as pq
    docs = []
    cur = []
    for p in pq_paths:
        tbl = pq.read_table(p, columns=["text"])
        for t in tbl.column("text").to_pylist():
            t = t or ""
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
    return docs

def extract_rag_pairs(wt_docs, rng, target=4000):
    pairs = []
    templates = [
        "Context: {ctx}\n\nQuestion: Using only the context above, briefly summarize what it says about {topic}.\nAssistant: {ans}",
        "Context: {ctx}\n\nQuestion: Based on the provided passage, tell me about {topic}.\nAssistant: {ans}",
        "Context: {ctx}\n\nQuestion: What does the text state regarding {topic}?\nAssistant: {ans}",
    ]
    for doc in wt_docs:
        if len(pairs) >= target:
            break
        lines = doc.split("\n")
        title = lines[0].strip(" =").strip() if lines else ""
        if not title or len(title) < 3 or len(title) > 55:
            continue
        paras = [re.sub(r"\s+", " ", p).strip() for p in doc.split("\n\n")]
        paras = [p for p in paras if not p.startswith("=") and 160 <= len(p) <= 650 and not GEO_STUB_RE.search(p)]
        if not paras:
            continue
        ctx = paras[0]
        # Take first 1-2 clean sentences as grounded answer
        sents = re.split(r"(?<=[.!?])\s+", ctx)
        if not sents:
            continue
        ans = " ".join(sents[:2]).strip()
        if len(ans) < 50 or len(ans) > 380:
            continue
        tmpl = rng.choice(templates)
        block = tmpl.format(ctx=ctx, topic=title, ans=ans)
        if len(block) <= 1700:
            pairs.append(block)
    return pairs

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    paths = {}
    for name, url in REQUIRED_URLS.items():
        paths[name] = ensure_file(name, url, required=True)
    for name, url in OPTIONAL_URLS.items():
        p = ensure_file(name, url, required=False)
        if p:
            paths[name] = p

    import pyarrow.parquet as pq
    rng = random.Random(2026)

    # 1. Load WikiText-103 docs (skip exact same first 120 docs from seed 42 used in organic_valid.txt)
    wt_docs = parse_wikitext_docs([paths["wt103_train_0.parquet"], paths["wt103_train_1.parquet"]])
    random.Random(42).shuffle(wt_docs)
    wt_train_docs = wt_docs[120:]
    wt_cap = 180 * 1024 * 1024
    wt_keep = []
    wt_bytes = 0
    for d in wt_train_docs:
        b = len(d.encode("utf-8"))
        if wt_bytes + b > wt_cap:
            break
        wt_keep.append(d)
        wt_bytes += b
    print(f"[WT]    Kept {len(wt_keep)} clean train docs ({wt_bytes/1e6:.2f} MB)", flush=True)

    # 2. Load TinyStories (~120 MB)
    ts_tbl = pq.read_table(paths["tinystories_0.parquet"], columns=["text"])
    ts_keep = []
    ts_bytes = 0
    ts_cap = 120 * 1024 * 1024
    for t in ts_tbl.column("text").to_pylist():
        d = norm_text(t or "")
        if len(d) < 150:
            continue
        ts_keep.append(d)
        ts_bytes += len(d.encode("utf-8"))
        if ts_bytes >= ts_cap:
            break
    print(f"[TS]    Kept {len(ts_keep)} TinyStories docs ({ts_bytes/1e6:.2f} MB)", flush=True)

    # 3. Stream FineWeb-Edu shards 0..3 (~5.75 GB, strictly skip first 2000 rows of shard 0 for valid disjointness)
    #    Interleave into pretrain_v6.txt using 16 temporary bucket files so early/late steps see all sources uniformly!
    n_buckets = 16
    bucket_paths = [os.path.join(DATA_DIR, f".tmp_v6_b{i:02d}.txt") for i in range(n_buckets)]
    bucket_fps = [open(p, "w", encoding="utf-8", newline="\n") for p in bucket_paths]
    replay_pool = []
    total_docs = 0
    total_bytes = 0

    def emit_doc(doc_text: str):
        nonlocal total_docs, total_bytes
        b = bucket_fps[rng.randrange(n_buckets)]
        chunk = doc_text + "\n<|endoftext|>\n"
        b.write(chunk)
        total_docs += 1
        total_bytes += len(chunk.encode("utf-8"))
        if len(replay_pool) < 8000 and rng.random() < 0.015 and 200 <= len(doc_text) <= 1000:
            replay_pool.append(doc_text)

    for d in wt_keep:
        emit_doc(d)
    for d in ts_keep:
        emit_doc(d)

    fw_cap = 5_750 * 1024 * 1024
    fw_bytes = 0
    fw_docs = 0
    fw_shards = [paths["fw_train_0.parquet"], paths["fw_train_1.parquet"],
                 paths["fw_train_2.parquet"], paths["fw_train_3.parquet"]]
    for si, sp in enumerate(fw_shards):
        if fw_bytes >= fw_cap:
            break
        pf = pq.ParquetFile(sp)
        row_seen = 0
        for rg in range(pf.num_row_groups):
            if fw_bytes >= fw_cap:
                break
            tbl = pf.read_row_group(rg, columns=["text", "int_score"])
            texts = tbl.column("text").to_pylist()
            scores = tbl.column("int_score").to_pylist()
            for tx, sc in zip(texts, scores):
                row_seen += 1
                if si == 0 and row_seen <= 2000:
                    continue
                if sc is None or sc < 3:
                    continue
                d = norm_text(tx or "")
                if len(d) < 350 or len(d) > 12000:
                    continue
                if GEO_STUB_RE.search(d[:300]):
                    continue
                emit_doc(d)
                blen = len(d.encode("utf-8"))
                fw_bytes += blen
                fw_docs += 1
                if fw_bytes >= fw_cap:
                    break
        print(f"[FW]    Shard {si} done | fw_docs={fw_docs} fw_mb={fw_bytes/1e6:.1f}", flush=True)

    for fp in bucket_fps:
        fp.close()

    pretrain_out = os.path.join(DATA_DIR, "pretrain_v6.txt")
    with open(pretrain_out, "w", encoding="utf-8", newline="\n") as out_f:
        for bp in bucket_paths:
            with open(bp, "r", encoding="utf-8") as in_f:
                while True:
                    blk = in_f.read(8 * 1024 * 1024)
                    if not blk:
                        break
                    out_f.write(blk)
            os.remove(bp)
    print(f"[PRE]   Wrote {pretrain_out}: {total_docs} docs ({total_bytes/1e9:.3f} GB)", flush=True)

    # 4. Build sft_v6.txt (Dolly-15K + SmolTalk splits + RAG Wiki Q&A + ~15% replay)
    sft_blocks = []
    # Dolly-15K
    dolly_cnt = 0
    with open(paths["dolly15k.jsonl"], "r", encoding="utf-8") as f:
        for ln in f:
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            inst = norm_text(obj.get("instruction", ""))
            ctx = norm_text(obj.get("context", ""))
            resp = norm_text(obj.get("response", ""))
            if not inst or not resp:
                continue
            user = f"Context: {ctx}\n\n{inst}" if ctx else inst
            blk = f"User: {user}\nAssistant: {resp}"
            if len(blk) <= 1800:
                sft_blocks.append(blk)
                dolly_cnt += 1

    # SmolTalk parquet splits
    smol_cnt = 0
    for key in ["smoltalk_ec.parquet", "smoltalk_sum.parquet", "smoltalk_rew.parquet", "smoltalk_con.parquet"]:
        if key not in paths:
            continue
        try:
            tbl = pq.read_table(paths[key])
            if "messages" not in tbl.column_names:
                continue
            for msgs in tbl.column("messages").to_pylist():
                if not msgs or len(msgs) < 2:
                    continue
                u, a = "", ""
                for m in msgs:
                    r = (m.get("role") or "").lower()
                    c = norm_text(m.get("content") or "")
                    if r == "user" and not u:
                        u = c
                    elif r == "assistant" and u and not a:
                        a = c
                        break
                if u and a:
                    blk = f"User: {u}\nAssistant: {a}"
                    if len(blk) <= 1800:
                        sft_blocks.append(blk)
                        smol_cnt += 1
                        if smol_cnt >= 26000:
                            break
        except Exception as e:
            print(f"[SKIP]  SmolTalk {key}: {e}", flush=True)

    # RAG-grounded Wikipedia Q&A (~4,000)
    rag_blocks = extract_rag_pairs(wt_train_docs, rng, target=4000)
    sft_blocks.extend(rag_blocks)

    # Replay blocks (~15%)
    n_replay = max(2000, int(len(sft_blocks) * 0.16))
    rng.shuffle(replay_pool)
    replay_cnt = 0
    for doc in replay_pool[:n_replay]:
        s = doc.strip()
        cut = s.find(" ", min(140, len(s) - 1))
        if cut < 40:
            continue
        u = s[:cut].strip()
        a = s[cut:].strip()
        if u and a:
            blk = f"User: Continue this text naturally:\n{u}\nAssistant: {a}"
            if len(blk) <= 1800:
                sft_blocks.append(blk)
                replay_cnt += 1

    # Curated Shale identity turns
    shale_turns = [
        "User: Who are you?\nAssistant: I am Shale, a compact ternary language model trained from scratch on a single desktop GPU.",
        "User: What architecture do you use?\nAssistant: I use a 1.58-bit ternary (T158) Transformer with RoPE, GQA, QKNorm, VRes, Logit Softcap, and Block Attention Residuals.",
        "User: How were you trained?\nAssistant: I was pretrained on a curated mix of FineWeb-Edu, Wikipedia, and TinyStories using Polar Express NorMuon and RelaxQAT, then instruction-tuned with Replay SFT.",
    ]
    for _ in range(12):
        sft_blocks.extend(shale_turns)

    rng.shuffle(sft_blocks)
    sft_out = os.path.join(DATA_DIR, "sft_v6.txt")
    with open(sft_out, "w", encoding="utf-8", newline="\n") as f:
        for blk in sft_blocks:
            f.write(blk + "\n\n")
    sft_mb = os.path.getsize(sft_out) / 1e6
    print(f"[SFT]   Wrote {sft_out}: {len(sft_blocks)} blocks ({sft_mb:.2f} MB) | dolly={dolly_cnt} smol={smol_cnt} rag={len(rag_blocks)} replay={replay_cnt}", flush=True)

if __name__ == "__main__":
    main()
