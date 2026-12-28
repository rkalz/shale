"""Base v7 corpus document builders: textbooks_oer, wikipedia_2026, papers, books."""

from __future__ import annotations

import gzip
import json
import os
import random
import re

from _desktop_lib.corpus_base_common import (
    DOM_DIR,
    GB,
    GEO_STUB_RE,
    MB,
    RAW_DIR,
    SKIP_WIKI_SECTIONS,
    TARGETS,
    chunk_long_doc,
    norm_text,
    strip_gutenberg_boilerplate,
    write_doc,
)


def build_textbooks_oer(manifest, excl_titles):
    out_p = os.path.join(DOM_DIR, "05_textbooks_oer.txt")
    target = TARGETS["05_textbooks_oer"]
    n_bytes = 0
    n_docs = 0
    breakdown = {}
    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        for prefix, cnt in [("libretexts", 64), ("pressbooks", 64), ("doab", 24)]:
            pb = 0
            pd = 0
            for i in range(cnt):
                if n_bytes >= target:
                    break
                gp = os.path.join(RAW_DIR, f"{prefix}_{i:02d}.jsonl.gz")
                if not os.path.exists(gp):
                    continue
                with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                    for ln in f:
                        if n_bytes >= target:
                            break
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        txt = obj.get("text") or ""
                        b, d = chunk_long_doc(fp, txt, max_chunks=(6 if prefix == "doab" else 8), seg_sz=12000)
                        pb += b
                        pd += d
                        n_bytes += b
                        n_docs += d
            breakdown[prefix] = {"docs": pd, "mb": round(pb / MB, 1)}
            print(f"[OER]   {prefix:12s} | docs={pd:6d} mb={pb/MB:6.1f} | total={n_bytes/GB:.3f} GB", flush=True)

        wb = 0
        wd = 0
        gp = os.path.join(RAW_DIR, "cp_wikimedia_0000.json.gz")
        if n_bytes < target and os.path.exists(gp):
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if n_bytes >= target:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    meta = obj.get("metadata") or {}
                    title = (meta.get("title") or "").strip().lower()
                    if title and title in excl_titles:
                        continue
                    txt = obj.get("text") or ""
                    if GEO_STUB_RE.search(txt[:350]):
                        continue
                    b, d = chunk_long_doc(fp, txt, max_chunks=4, seg_sz=14000)
                    wb += b
                    wd += d
                    n_bytes += b
                    n_docs += d
        breakdown["cp_wikimedia_filtered"] = {"docs": wd, "mb": round(wb / MB, 1)}
        print(f"[OER]   cp_wikimedia | docs={wd:6d} mb={wb/MB:6.1f} | total={n_bytes/GB:.3f} GB", flush=True)

    manifest["domains"]["05_textbooks_oer"] = {
        "file": "domains/05_textbooks_oer.txt",
        "sources": ["common-pile/comma libretexts + pressbooks + doab (100% human open textbooks)", "common-pile/wikimedia_filtered"],
        "docs": n_docs, "bytes": n_bytes, "breakdown": breakdown,
    }


def extract_wiki_parts(node, out_paras):
    if isinstance(node, dict):
        ntype = (node.get("type") or "").lower()
        name = (node.get("name") or "").strip().lower()
        if ntype == "section" and name in SKIP_WIKI_SECTIONS:
            return
        if ntype == "paragraph":
            val = (node.get("value") or "").strip()
            if val:
                out_paras.append(val)
            return
        if ntype == "list":
            for hp in (node.get("has_parts") or []):
                if isinstance(hp, dict) and hp.get("value"):
                    v = hp["value"].strip()
                    if v:
                        out_paras.append("- " + v)
            return
        for hp in (node.get("has_parts") or []):
            extract_wiki_parts(hp, out_paras)
    elif isinstance(node, list):
        for item in node:
            extract_wiki_parts(item, out_paras)


def build_wikipedia_2026(manifest, excl_titles):
    import pyarrow.parquet as pq
    out_p = os.path.join(DOM_DIR, "06_wikipedia_2026.txt")
    target = TARGETS["06_wikipedia_2026"]
    shards = [0, 10, 20, 30, 40, 50, 60, 70]
    per_shard_cap = target // len(shards) + 80 * MB
    n_bytes = 0
    n_docs = 0
    skipped_val = 0
    rag_pairs = []
    rng = random.Random(2026)
    templates = [
        "Context: {ctx}\n\nQuestion: Using only the context above, briefly summarize what it says about {topic}.\nAssistant: {ans}",
        "Context: {ctx}\n\nQuestion: Based on the provided passage, tell me about {topic}.\nAssistant: {ans}",
        "Context: {ctx}\n\nQuestion: What does the text state regarding {topic}?\nAssistant: {ans}",
    ]

    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        for i in shards:
            if n_bytes >= target:
                break
            sp = os.path.join(RAW_DIR, f"enwiki26_{i}.parquet")
            if not os.path.exists(sp):
                continue
            sb = 0
            pf = pq.ParquetFile(sp)
            cols = [c for c in ["name", "abstract", "sections"] if c in pf.schema_arrow.names]
            for rg in range(pf.num_row_groups):
                if sb >= per_shard_cap or n_bytes >= target:
                    break
                tbl = pf.read_row_group(rg, columns=cols)
                names = tbl.column("name").to_pylist()
                abs_list = tbl.column("abstract").to_pylist() if "abstract" in cols else [""] * len(names)
                secs_list = tbl.column("sections").to_pylist() if "sections" in cols else [""] * len(names)
                for nm, ab, sc_raw in zip(names, abs_list, secs_list):
                    title = (nm or "").strip()
                    if title.lower() in excl_titles:
                        skipped_val += 1
                        continue
                    paras = []
                    if sc_raw:
                        try:
                            secs = json.loads(sc_raw) if isinstance(sc_raw, str) else sc_raw
                            extract_wiki_parts(secs, paras)
                        except Exception:
                            pass
                    if not paras and ab:
                        paras = [ab.strip()]
                    body = norm_text("\n\n".join(paras))
                    if len(body) < 450 or GEO_STUB_RE.search(body[:350]):
                        continue
                    if len(body) > 22000:
                        body = body[:22000].rsplit("\n", 1)[0].strip()
                    d = f"= {title} =\n\n{body}" if title else body
                    b = write_doc(fp, d)
                    sb += b
                    n_bytes += b
                    n_docs += 1
                    if len(rag_pairs) < 4500 and title and 3 <= len(title) <= 55 and paras and rng.random() < 0.05:
                        ctx = norm_text(paras[0]).replace("\n", " ")
                        if 160 <= len(ctx) <= 650 and not GEO_STUB_RE.search(ctx):
                            sents = re.split(r"(?<=[.!?])\s+", ctx)
                            ans = " ".join(sents[:2]).strip()
                            if 50 <= len(ans) <= 380:
                                blk = rng.choice(templates).format(ctx=ctx, topic=title, ans=ans)
                                if len(blk) <= 1700:
                                    rag_pairs.append(blk)
                    if sb >= per_shard_cap or n_bytes >= target:
                        break
            print(f"[WIKI26] shard={i:2d} | shard_mb={sb/MB:5.1f} total={n_bytes/GB:.3f} GB skipped_val={skipped_val} rag={len(rag_pairs)}", flush=True)

    manifest["domains"]["06_wikipedia_2026"] = {
        "file": "domains/06_wikipedia_2026.txt",
        "sources": ["wikimedia/structured-wikipedia enwiki (Dec 2026, shards 0,10,20,30,40,50,60,70; val titles & geo stubs excluded)"],
        "docs": n_docs, "bytes": n_bytes, "skipped_val_titles": skipped_val,
    }
    return rag_pairs


def build_papers(manifest):
    out_p = os.path.join(DOM_DIR, "07_papers.txt")
    target = TARGETS["07_papers"]
    ax_cap = int(1.2 * GB)
    n_bytes = 0
    n_docs = 0
    breakdown = {}
    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        ab = 0
        ad = 0
        for i in [0, 4]:
            if ab >= ax_cap or n_bytes >= target:
                break
            gp = os.path.join(RAW_DIR, f"cp_arxiv_{i:04d}.json.gz")
            if not os.path.exists(gp):
                continue
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if ab >= ax_cap or n_bytes >= target:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    b, d = chunk_long_doc(fp, obj.get("text") or "", max_chunks=4, seg_sz=16000)
                    ab += b
                    ad += d
                    n_bytes += b
                    n_docs += d
        breakdown["cp_arxiv_filtered"] = {"docs": ad, "mb": round(ab / MB, 1)}
        print(f"[PAPER] cp_arxiv | docs={ad} mb={ab/MB:.1f}", flush=True)

        pb = 0
        pd = 0
        gp = os.path.join(RAW_DIR, "cp_pes2o_00.jsonl.gz")
        if n_bytes < target and os.path.exists(gp):
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if n_bytes >= target:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    b, d = chunk_long_doc(fp, obj.get("text") or "", max_chunks=3, seg_sz=16000)
                    pb += b
                    pd += d
                    n_bytes += b
                    n_docs += d
        breakdown["cp_pes2o"] = {"docs": pd, "mb": round(pb / MB, 1)}
        print(f"[PAPER] cp_pes2o | docs={pd} mb={pb/MB:.1f} | total={n_bytes/GB:.3f} GB", flush=True)

    manifest["domains"]["07_papers"] = {
        "file": "domains/07_papers.txt",
        "sources": ["common-pile/arxiv_papers_filtered", "common-pile/comma peS2o"],
        "docs": n_docs, "bytes": n_bytes, "breakdown": breakdown,
    }


def build_books(manifest):
    import pyarrow.parquet as pq
    out_p = os.path.join(DOM_DIR, "08_books.txt")
    target = TARGETS["08_books"]
    n_bytes = 0
    n_docs = 0
    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        for i in [0, 8, 16, 24, 32, 40]:
            if n_bytes >= target:
                break
            sp = os.path.join(RAW_DIR, f"gutenberg_{i}.parquet")
            if not os.path.exists(sp):
                continue
            pf = pq.ParquetFile(sp)
            for rg in range(pf.num_row_groups):
                if n_bytes >= target:
                    break
                tbl = pf.read_row_group(rg, columns=["text"])
                for raw in tbl.column("text").to_pylist():
                    if n_bytes >= target:
                        break
                    t = strip_gutenberg_boilerplate(raw or "")
                    b, d = chunk_long_doc(fp, t, max_chunks=6, seg_sz=12000)
                    n_bytes += b
                    n_docs += d
            print(f"[BOOKS] gutenberg_{i:2d} | total={n_bytes/GB:.3f} GB docs={n_docs}", flush=True)
    manifest["domains"]["08_books"] = {
        "file": "domains/08_books.txt",
        "sources": ["manu/project_gutenberg EN (shards 0,8,16,24,32,40; boilerplate stripped, chunked; zero TinyStories)"],
        "docs": n_docs, "bytes": n_bytes,
    }
