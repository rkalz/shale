#!/usr/bin/env python3
"""Prepare modular v7 (~24 GB / ~6B-token) 100% human-curated, anti-collapse,
fresh (Dec 2026) text-only corpus + human SFT packs on F:\\shale-data\\v7.

Zero unaudited bulk AI-generated datasets:
  - NO Cosmopedia-v2, NO TinyStories, NO SmolTalk,
  - NO Magicoder, NO CodeFeedback, NO MetaMathQA.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import sys
import time

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.corpus_base_builders import (  # noqa: E402, F401
    build_code,
    build_math,
    build_stackexchange,
    build_web_edu,
)
from _desktop_lib.corpus_base_common import (  # noqa: E402, F401
    DOM_DIR,
    DOWNLOADS,
    GB,
    GEO_STUB_RE,
    LEGACY_DATA,
    LEGACY_RAW,
    MB,
    RAW_DIR,
    REFUSAL_RE,
    SFT_DIR,
    SKIP_WIKI_SECTIONS,
    STACK_LANGS,
    TARGETS,
    V7_DIR,
    chunk_long_doc,
    dl_one,
    is_clean_code,
    load_excluded_wiki_titles,
    norm_code,
    norm_text,
    strip_gutenberg_boilerplate,
    write_doc,
)
from _desktop_lib.corpus_base_docs import (  # noqa: E402, F401
    build_books,
    build_papers,
    build_textbooks_oer,
    build_wikipedia_2026,
    extract_wiki_parts,
)


def interleave_base_corpus():
    n_buckets = 32
    rng = random.Random(202607)
    bpaths = [os.path.join(V7_DIR, f".tmp_v7_b{i:02d}.txt") for i in range(n_buckets)]
    bfps = [open(p, "w", encoding="utf-8", newline="\n") for p in bpaths]
    total_docs = 0
    total_bytes = 0
    delim = "<|endoftext|>"

    for name in sorted(TARGETS.keys()):
        dp = os.path.join(DOM_DIR, f"{name}.txt")
        if not os.path.exists(dp):
            continue
        cur = []
        d_docs = 0
        with open(dp, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.strip() == delim:
                    if cur:
                        chunk = "".join(cur) + delim + "\n"
                        bfps[rng.randrange(n_buckets)].write(chunk)
                        total_bytes += len(chunk.encode("utf-8"))
                        total_docs += 1
                        d_docs += 1
                        cur = []
                else:
                    cur.append(ln)
            if cur:
                chunk = "".join(cur) + delim + "\n"
                bfps[rng.randrange(n_buckets)].write(chunk)
                total_bytes += len(chunk.encode("utf-8"))
                total_docs += 1
                d_docs += 1
        print(f"[MIX]   Shuffled {name:18s}: {d_docs:7d} docs", flush=True)

    for fp in bfps:
        fp.close()

    out_p = os.path.join(V7_DIR, "pretrain_v7_base.txt")
    with open(out_p, "w", encoding="utf-8", newline="\n") as out_f:
        for bp in bpaths:
            with open(bp, "r", encoding="utf-8") as in_f:
                while True:
                    blk = in_f.read(16 * MB)
                    if not blk:
                        break
                    out_f.write(blk)
            os.remove(bp)
    print(f"[BASE]  Wrote {out_p}: {total_docs} docs ({total_bytes/GB:.3f} GB)", flush=True)
    return total_docs, total_bytes


def ok_pair(u: str, a: str, max_chars=2400) -> bool:
    if not u or not a or len(u) < 4 or len(a) < 8:
        return False
    if len(u) + len(a) > max_chars or REFUSAL_RE.search(a):
        return False
    return True


def write_sft_file(path: str, blocks: list):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for blk in blocks:
            f.write(blk + "\n\n")


def build_sft_packs(manifest, se_code_qa, se_math_qa, rag_pairs):
    import pyarrow.parquet as pq
    rng = random.Random(2026)

    gen = []
    code_sft = list(se_code_qa)
    math_sft = list(se_math_qa)
    writ_sft = []

    p = os.path.join(RAW_DIR, "sft_no_robots.parquet")
    nr_cnt = 0
    if os.path.exists(p):
        tbl = pq.read_table(p, columns=["messages", "category"])
        for msgs, cat in zip(tbl.column("messages").to_pylist(), tbl.column("category").to_pylist()):
            if not msgs or len(msgs) < 2:
                continue
            u, a = "", ""
            for m in msgs:
                r = (m.get("role") or "").lower()
                c = (m.get("content") or "").strip()
                if r == "user" and not u:
                    u = c
                elif r == "assistant" and u and not a:
                    a = c
                    break
            cat_l = (cat or "").lower()
            if "cod" in cat_l:
                u = norm_text(u)
                a = norm_code(a)
                if ok_pair(u, a, 2600):
                    code_sft.append(f"User: {u}\nAssistant: {a}")
                    nr_cnt += 1
            elif any(k in cat_l for k in ["rewrite", "summarize", "brainstorm", "generation", "creative"]):
                u = norm_text(u)
                a = norm_text(a)
                if ok_pair(u, a, 2400):
                    writ_sft.append(f"User: {u}\nAssistant: {a}")
                    nr_cnt += 1
            else:
                u = norm_text(u)
                a = norm_text(a)
                if ok_pair(u, a, 2400):
                    gen.append(f"User: {u}\nAssistant: {a}")
                    nr_cnt += 1
    print(f"[SFT]   no_robots: {nr_cnt} human pairs", flush=True)

    p = os.path.join(RAW_DIR, "sft_oasst2.parquet")
    oa_cnt = 0
    if os.path.exists(p):
        tbl = pq.read_table(p, columns=["message_id", "parent_id", "text", "role", "lang", "deleted", "rank", "synthetic"])
        ids = tbl.column("message_id").to_pylist()
        pids = tbl.column("parent_id").to_pylist()
        texts = tbl.column("text").to_pylist()
        roles = tbl.column("role").to_pylist()
        langs = tbl.column("lang").to_pylist()
        dels = tbl.column("deleted").to_pylist()
        ranks = tbl.column("rank").to_pylist()
        syns = tbl.column("synthetic").to_pylist()
        prompters = {}
        for mid, tx, rl, lg, dl, sy in zip(ids, texts, roles, langs, dels, syns):
            if lg == "en" and not dl and not sy and rl == "prompter":
                prompters[mid] = norm_text(tx or "")
        for pid, tx, rl, lg, dl, rk, sy in zip(pids, texts, roles, langs, dels, ranks, syns):
            if lg == "en" and not dl and not sy and rl == "assistant" and rk == 0 and pid in prompters:
                u = prompters[pid]
                a = norm_text(tx or "")
                if ok_pair(u, a, 2400):
                    gen.append(f"User: {u}\nAssistant: {a}")
                    oa_cnt += 1
    print(f"[SFT]   oasst2 (human, en, rank=0): {oa_cnt} pairs", flush=True)

    dolly_p = os.path.join(LEGACY_RAW, "dolly15k.jsonl")
    dl_cnt = 0
    if os.path.exists(dolly_p):
        with open(dolly_p, "r", encoding="utf-8") as f:
            for ln in f:
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                inst = norm_text(obj.get("instruction", ""))
                ctx = norm_text(obj.get("context", ""))
                resp = norm_text(obj.get("response", ""))
                u = f"Context: {ctx}\n\n{inst}" if ctx else inst
                if ok_pair(u, resp, 2200):
                    gen.append(f"User: {u}\nAssistant: {resp}")
                    dl_cnt += 1
    print(f"[SFT]   dolly-15k: {dl_cnt} pairs", flush=True)

    gen.extend(rag_pairs)
    shale_turns = [
        "User: Who are you?\nAssistant: I am Shale, a compact ternary language model trained from scratch on a single desktop GPU.",
        "User: What architecture do you use?\nAssistant: I use a 1.58-bit ternary (T158) Transformer with RoPE, GQA, QKNorm, VRes, Logit Softcap, and Block Attention Residuals.",
        "User: What can you help with?\nAssistant: I can help with general questions, writing, summarization, math reasoning, and programming in Python, C, C++, JavaScript, Rust, and more.",
    ]
    for _ in range(12):
        gen.extend(shale_turns)

    p = os.path.join(RAW_DIR, "sft_gsm8k.parquet")
    gm_cnt = 0
    if os.path.exists(p):
        tbl = pq.read_table(p, columns=["question", "answer"])
        for q, a in zip(tbl.column("question").to_pylist(), tbl.column("answer").to_pylist()):
            q = norm_text(q or "")
            a = norm_text(a or "")
            if ok_pair(q, a, 2200):
                math_sft.append(f"User: {q}\nAssistant: {a}")
                gm_cnt += 1
    print(f"[SFT]   gsm8k: {gm_cnt} pairs", flush=True)

    p = os.path.join(RAW_DIR, "sft_writing_0.parquet")
    wp_cnt = 0
    if os.path.exists(p):
        tbl = pq.read_table(p, columns=["prompt", "story"])
        ps = tbl.column("prompt").to_pylist()
        ss = tbl.column("story").to_pylist()
        idxs = list(range(len(ps)))
        rng.shuffle(idxs)
        for idx in idxs[:16000]:
            pr = re.sub(r"^\[\s*WP\s*\]\s*", "", norm_text(ps[idx] or ""), flags=re.IGNORECASE)
            st = norm_text(ss[idx] or "")
            if ok_pair(pr, st, 2400):
                writ_sft.append(f"User: Write a story based on this prompt: {pr}\nAssistant: {st}")
                wp_cnt += 1
    print(f"[SFT]   writingprompts: {wp_cnt} pairs", flush=True)

    rng.shuffle(gen)
    rng.shuffle(code_sft)
    rng.shuffle(math_sft)
    rng.shuffle(writ_sft)

    write_sft_file(os.path.join(SFT_DIR, "sft_general.txt"), gen)
    write_sft_file(os.path.join(SFT_DIR, "sft_code.txt"), code_sft)
    write_sft_file(os.path.join(SFT_DIR, "sft_math.txt"), math_sft)
    write_sft_file(os.path.join(SFT_DIR, "sft_writing.txt"), writ_sft)

    bal = gen[:22000] + code_sft[:15000] + math_sft[:12000] + writ_sft[:8000]
    rng.shuffle(bal)
    write_sft_file(os.path.join(SFT_DIR, "sft_v7_balanced.txt"), bal)

    manifest["sft"] = {
        "sft_general": len(gen),
        "sft_code": len(code_sft),
        "sft_math": len(math_sft),
        "sft_writing": len(writ_sft),
        "sft_v7_balanced": len(bal),
        "rag_wiki26": len(rag_pairs),
    }
    print(f"[SFT]   TOTAL general={len(gen)} code={len(code_sft)} math={len(math_sft)} writing={len(writ_sft)} balanced={len(bal)}", flush=True)


def main():
    t0 = time.time()
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(DOM_DIR, exist_ok=True)
    os.makedirs(SFT_DIR, exist_ok=True)

    print(f"[DL]    Downloading/checking {len(DOWNLOADS)} human-curated files (max_workers=3) ...", flush=True)
    fails = []
    tot_dl = 0
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(dl_one, nm, url): nm for nm, url in DOWNLOADS}
        for fut in as_completed(futs):
            nm, st, sz = fut.result()
            tot_dl += sz
            done_cnt += 1
            if not (nm.startswith(("libretexts_", "pressbooks_")) and st in ("DONE", "CACHE") and done_cnt % 16 != 0):
                print(f"  [{st:7s}] ({done_cnt:3d}/{len(DOWNLOADS)}) {nm:28s} {sz/MB:7.1f} MB", flush=True)
            if st.startswith("FAIL"):
                fails.append((nm, st))
    if fails:
        print(f"[WARN]  {len(fails)} downloads failed: {fails[:15]}", flush=True)
    print(f"[DL]    Downloaded/checked pool: {tot_dl/GB:.2f} GB ({time.time()-t0:.1f}s)", flush=True)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "human-curated/human-audited anti-collapse; Dec 2026 Wikipedia",
        "domains": {},
        "failed_downloads": fails,
    }
    excl_titles = load_excluded_wiki_titles()

    build_web_edu(manifest)
    build_code(manifest)
    se_code_qa, se_math_qa = build_stackexchange(manifest)
    build_math(manifest)
    build_textbooks_oer(manifest, excl_titles)
    rag_pairs = build_wikipedia_2026(manifest, excl_titles)
    build_papers(manifest)
    build_books(manifest)

    total_docs, total_bytes = interleave_base_corpus()
    manifest["pretrain_v7_base"] = {"file": "pretrain_v7_base.txt", "docs": total_docs, "bytes": total_bytes}
    for k, v in manifest["domains"].items():
        v["pct"] = round(100.0 * v["bytes"] / max(1, total_bytes), 2)

    build_sft_packs(manifest, se_code_qa, se_math_qa, rag_pairs)

    mp = os.path.join(V7_DIR, "manifest.json")
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[DONE]  v7 human-curated corpus complete in {(time.time()-t0)/60:.1f} min -> {mp}", flush=True)
    for k, v in sorted(manifest["domains"].items()):
        print(f"   {k:18s}: {v['bytes']/GB:5.3f} GB ({v['pct']:5.2f}%) | {v['docs']:8d} docs", flush=True)


if __name__ == "__main__":
    main()
