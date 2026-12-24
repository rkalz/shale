#!/usr/bin/env python3
"""Prepare modular v7 (~24 GB / ~6B-token) 100% human-curated, anti-collapse,
fresh (Dec 2026) text-only corpus + human SFT packs on F:\\shale-data\\v7.

Zero unaudited bulk AI-generated datasets:
  - NO Cosmopedia-v2, NO TinyStories, NO SmolTalk,
  - NO Magicoder, NO CodeFeedback, NO MetaMathQA.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
import random
import re
import subprocess
import time

LEGACY_RAW = "/mnt/f/shale-data/raw"
LEGACY_DATA = "/mnt/f/shale-data"
V7_DIR = "/mnt/f/shale-data/v7"
RAW_DIR = os.path.join(V7_DIR, "raw")
DOM_DIR = os.path.join(V7_DIR, "domains")
SFT_DIR = os.path.join(V7_DIR, "sft")

GB = 1024 * 1024 * 1024
MB = 1024 * 1024

TARGETS = {
    "01_web_edu":        int(6.0 * GB),
    "02_code":           int(4.5 * GB),
    "03_stackexchange":  int(2.8 * GB),
    "04_math_stem":      int(2.4 * GB),
    "05_textbooks_oer":  int(2.2 * GB),
    "06_wikipedia_2026": int(2.5 * GB),
    "07_papers":         int(2.0 * GB),
    "08_books":          int(1.6 * GB),
}

STACK_LANGS = [
    ("python",     180 * MB),
    ("c",          180 * MB),
    ("c++",        200 * MB),
    ("javascript", 180 * MB),
    ("typescript", 140 * MB),
    ("rust",       180 * MB),
    ("go",         150 * MB),
    ("java",       120 * MB),
    ("c-sharp",    110 * MB),
    ("sql",        120 * MB),
    ("shell",       60 * MB),
    ("cuda",       100 * MB),
    ("glsl",        70 * MB),
    ("html",        90 * MB),
    ("css",         70 * MB),
    ("markdown",    80 * MB),
    ("kotlin",      60 * MB),
    ("ruby",        60 * MB),
    ("php",         60 * MB),
    ("lua",         60 * MB),
    ("r",           60 * MB),
    ("scala",       60 * MB),
    ("cmake",       50 * MB),
    ("dockerfile",  40 * MB),
    ("zig",        100 * MB),
]

DOWNLOADS = [
    # Common Pile: Stack v2 Edu filtered (permissive, human-written, education-scored)
    *[
        (f"stack_edu_{i:04d}.json.gz",
         f"https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-{i:04d}.json.gz")
        for i in [0, 20, 40, 60]
    ],
    # Common Pile: StackExchange filtered (3 spread shards -> StackOverflow, Math, Physics, CS, Unix, etc.)
    *[
        (f"se_{i:04d}.json.gz",
         f"https://huggingface.co/datasets/common-pile/stackexchange_filtered/resolve/main/stackexchange-dolma-{i:04d}.json.gz")
        for i in [10, 20, 35]
    ],
    # Common Pile Comma: real human open textbooks (LibreTexts, Pressbooks, DOAB)
    *[
        (f"libretexts_{i:02d}.jsonl.gz",
         f"https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/libretexts/libretexts.chunk.{i:02d}.jsonl.gz")
        for i in range(64)
    ],
    *[
        (f"pressbooks_{i:02d}.jsonl.gz",
         f"https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/pressbooks/pressbooks.chunk.{i:02d}.jsonl.gz")
        for i in range(64)
    ],
    *[
        (f"doab_{i:02d}.jsonl.gz",
         f"https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/doab/doab.chunk.{i:02d}.jsonl.gz")
        for i in range(24)
    ],
    # Common Pile: Wikimedia filtered (Wikibooks / Wikiversity / Wikisource top-up for textbooks)
    ("cp_wikimedia_0000.json.gz",
     "https://huggingface.co/datasets/common-pile/wikimedia_filtered/resolve/main/wikimedia-0000.json.gz"),
    # Official Wikimedia Enterprise Structured Wikipedia (Dec 2026!) - 8 spread shards
    *[
        (f"enwiki26_{i}.parquet",
         f"https://huggingface.co/datasets/wikimedia/structured-wikipedia/resolve/main/enwiki/data/enwiki_namespace_0_{i}.parquet")
        for i in [0, 10, 20, 30, 40, 50, 60, 70]
    ],
    # Common Pile: full-text CC-licensed arXiv + peS2o scientific papers
    ("cp_arxiv_0000.json.gz",
     "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0000.json.gz"),
    ("cp_arxiv_0004.json.gz",
     "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0004.json.gz"),
    ("cp_pes2o_00.jsonl.gz",
     "https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/peS2o/peS2o.chunk.00.jsonl.gz"),
    # 100% Human-written SFT datasets
    ("sft_no_robots.parquet",
     "https://huggingface.co/api/datasets/HuggingFaceH4/no_robots/parquet/default/train/0.parquet"),
    ("sft_oasst2.parquet",
     "https://huggingface.co/api/datasets/OpenAssistant/oasst2/parquet/default/train/0.parquet"),
]

GEO_STUB_RE = re.compile(
    r"\b(is a commune in|is a municipality in|is a village in|is a town in|is a census-designated place in|"
    r"is an unincorporated community in|is a hamlet in|is a civil parish in|is a barangay in|"
    r"is a district in the|is a populated place in|is a ghost town in)\b",
    re.IGNORECASE,
)

REFUSAL_RE = re.compile(
    r"(may not be meaningful|i'm here to help|i cannot assist|as a language model|as an ai language model)",
    re.IGNORECASE,
)

SKIP_WIKI_SECTIONS = {
    "references", "external links", "see also", "notes", "further reading",
    "bibliography", "citations", "sources", "notes and references", "gallery",
}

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

def norm_code(s: str) -> str:
    """Preserve exact indentation, quotes, and operators!"""
    if not s or "\x00" in s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\n{5,}", "\n\n\n", s)
    return s.strip("\n")

def is_clean_code(s: str, avg_len=None, max_len=None, alpha_frac=None, autogen=False) -> bool:
    if autogen:
        return False
    n = len(s)
    if n < 200 or n > 24000 or "\x00" in s:
        return False
    if avg_len is not None and avg_len > 160:
        return False
    if max_len is not None and max_len > 500:
        return False
    if alpha_frac is not None and alpha_frac < 0.25:
        return False
    lines = s.split("\n")
    if len(lines) < 5:
        return False
    if avg_len is None and n / len(lines) > 160:
        return False
    if max_len is None and max(len(ln) for ln in lines) > 500:
        return False
    if alpha_frac is None:
        alnum = sum(1 for c in s[:4096] if c.isalnum())
        if alnum / max(1, min(n, 4096)) < 0.25:
            return False
    return True

def dl_one(name: str, url: str) -> tuple:
    dst = os.path.join(RAW_DIR, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 100:
        return (name, "CACHE", os.path.getsize(dst))
    tmp = dst + ".tmp"
    rc = subprocess.call(
        ["curl", "-fL", "--retry", "4", "--retry-delay", "2", "-C", "-", "-sS", "-o", tmp, url]
    )
    if rc != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) < 50:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        return (name, f"FAIL({rc})", 0)
    os.replace(tmp, dst)
    return (name, "DONE", os.path.getsize(dst))

def write_doc(fp, doc: str) -> int:
    chunk = doc + "\n<|endoftext|>\n"
    fp.write(chunk)
    return len(chunk.encode("utf-8"))

def load_excluded_wiki_titles() -> set:
    titles = set()
    for fn in ["organic_valid.txt", "wikitext103_valid.txt", "wikitext103_test.txt"]:
        p = os.path.join(LEGACY_DATA, fn)
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                st = ln.strip()
                if st.startswith("= ") and st.endswith(" =") and not st.startswith("= ="):
                    t = st.strip(" =").strip().lower()
                    if t:
                        titles.add(t)
    print(f"[VAL]   Loaded {len(titles)} excluded Wikipedia validation/test titles", flush=True)
    return titles

def strip_gutenberg_boilerplate(text: str) -> str:
    m1 = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", text, re.IGNORECASE)
    if m1:
        text = text[m1.end():]
    m2 = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text, re.IGNORECASE)
    if m2:
        text = text[:m2.start()]
    return text.strip()

def build_web_edu(manifest):
    import pyarrow.parquet as pq
    out_p = os.path.join(DOM_DIR, "01_web_edu.txt")
    target = TARGETS["01_web_edu"]
    shards = [
        (0, os.path.join(LEGACY_RAW, "fw_train.parquet")),
        (1, os.path.join(LEGACY_RAW, "fw_train_1.parquet")),
        (2, os.path.join(LEGACY_RAW, "fw_train_2.parquet")),
        (3, os.path.join(LEGACY_RAW, "fw_train_3.parquet")),
        (4, os.path.join(RAW_DIR,    "fw_train_4.parquet")),
    ]
    n_bytes = 0
    n_docs = 0
    # Pass 1: int_score >= 4 (highest educational quality); Pass 2: int_score == 3 fallback to hit target
    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        for min_sc in [4, 3]:
            if n_bytes >= target:
                break
            for si, sp in shards:
                if n_bytes >= target or not os.path.exists(sp):
                    continue
                pf = pq.ParquetFile(sp)
                row_seen = 0
                for rg in range(pf.num_row_groups):
                    if n_bytes >= target:
                        break
                    tbl = pf.read_row_group(rg, columns=["text", "int_score"])
                    for tx, sc in zip(tbl.column("text").to_pylist(), tbl.column("int_score").to_pylist()):
                        row_seen += 1
                        if si == 0 and row_seen <= 2000:
                            continue
                        if sc is None:
                            continue
                        if min_sc == 4 and sc < 4:
                            continue
                        if min_sc == 3 and sc != 3:
                            continue
                        d = norm_text(tx or "")
                        if len(d) < 350 or len(d) > 16000 or GEO_STUB_RE.search(d[:300]):
                            continue
                        n_bytes += write_doc(fp, d)
                        n_docs += 1
                        if n_bytes >= target:
                            break
                print(f"[WEB]   min_sc={min_sc} shard={si} | docs={n_docs} size={n_bytes/GB:.3f} GB", flush=True)
    manifest["domains"]["01_web_edu"] = {
        "file": "domains/01_web_edu.txt",
        "sources": ["HuggingFaceFW/fineweb-edu sample/10BT shards 0..4 (score>=4 preferred, score=3 fill; skip shard0 first 2000 rows)"],
        "docs": n_docs, "bytes": n_bytes,
    }

def build_code(manifest):
    import pyarrow.parquet as pq
    out_p = os.path.join(DOM_DIR, "02_code.txt")
    target = TARGETS["02_code"]
    sv2_cap = int(2.5 * GB)
    n_bytes = 0
    n_docs = 0
    breakdown = {}
    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        # 1. Common Pile stackv2_edu_filtered (permissive human code, edu-scored)
        sv2_bytes = 0
        sv2_docs = 0
        for i in [0, 20, 40, 60]:
            if sv2_bytes >= sv2_cap or n_bytes >= target:
                break
            gp = os.path.join(RAW_DIR, f"stack_edu_{i:04d}.json.gz")
            if not os.path.exists(gp):
                continue
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if sv2_bytes >= sv2_cap or n_bytes >= target:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    sc = obj.get("int_score")
                    if sc is not None and sc < 3:
                        continue
                    code = norm_code(obj.get("text") or "")
                    if not is_clean_code(code):
                        continue
                    b = write_doc(fp, code)
                    sv2_bytes += b
                    n_bytes += b
                    sv2_docs += 1
                    n_docs += 1
            print(f"[CODE]  stackv2_edu_{i:04d} | sv2={sv2_bytes/GB:.3f} GB total={n_bytes/GB:.3f} GB", flush=True)
        breakdown["stackv2_edu_filtered"] = {"docs": sv2_docs, "mb": round(sv2_bytes / MB, 1)}

        # 2. Cached bigcode/the-stack-smol-xl (25 languages)
        st_bytes = 0
        st_docs = 0
        for lang, cap in STACK_LANGS:
            if n_bytes >= target:
                break
            jp = os.path.join(RAW_DIR, f"stack_{lang.replace('+', 'p')}.json")
            if not os.path.exists(jp):
                continue
            lb = 0
            with open(jp, "r", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if lb >= cap or n_bytes >= target:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    code = norm_code(obj.get("content") or "")
                    if not is_clean_code(
                        code,
                        avg_len=obj.get("avg_line_length"),
                        max_len=obj.get("max_line_length"),
                        alpha_frac=obj.get("alphanum_fraction"),
                    ):
                        continue
                    b = write_doc(fp, code)
                    lb += b
                    st_bytes += b
                    n_bytes += b
                    st_docs += 1
                    n_docs += 1
        breakdown["the_stack_smol_xl_25langs"] = {"docs": st_docs, "mb": round(st_bytes / MB, 1)}
        print(f"[CODE]  stack_smol_xl (25 langs) | st={st_bytes/GB:.3f} GB total={n_bytes/GB:.3f} GB", flush=True)

        # 3. Cached codeparrot/codeparrot-clean (Python)
        cp_bytes = 0
        cp_docs = 0
        for i in range(10):
            if n_bytes >= target:
                break
            sp = os.path.join(RAW_DIR, f"codeparrot_{i}.parquet")
            if not os.path.exists(sp):
                continue
            pf = pq.ParquetFile(sp)
            for rg in range(pf.num_row_groups):
                if n_bytes >= target:
                    break
                cols = ["content", "line_mean", "line_max", "alpha_frac", "autogenerated"]
                avail = [c for c in cols if c in pf.schema_arrow.names]
                tbl = pf.read_row_group(rg, columns=avail)
                contents = tbl.column("content").to_pylist()
                lmeans = tbl.column("line_mean").to_pylist() if "line_mean" in avail else [None] * len(contents)
                lmaxs = tbl.column("line_max").to_pylist() if "line_max" in avail else [None] * len(contents)
                afracs = tbl.column("alpha_frac").to_pylist() if "alpha_frac" in avail else [None] * len(contents)
                autos = tbl.column("autogenerated").to_pylist() if "autogenerated" in avail else [False] * len(contents)
                for code, lm, lx, af, ag in zip(contents, lmeans, lmaxs, afracs, autos):
                    c = norm_code(code or "")
                    if not is_clean_code(c, avg_len=lm, max_len=lx, alpha_frac=af, autogen=bool(ag)):
                        continue
                    b = write_doc(fp, c)
                    cp_bytes += b
                    n_bytes += b
                    cp_docs += 1
                    n_docs += 1
                    if n_bytes >= target:
                        break
        breakdown["codeparrot_clean_python"] = {"docs": cp_docs, "mb": round(cp_bytes / MB, 1)}
        print(f"[CODE]  codeparrot_clean | cp={cp_bytes/GB:.3f} GB total={n_bytes/GB:.3f} GB", flush=True)

    manifest["domains"]["02_code"] = {
        "file": "domains/02_code.txt",
        "sources": ["common-pile/stackv2_edu_filtered (int_score>=3)", "bigcode/the-stack-smol-xl (25 langs)", "codeparrot/codeparrot-clean (Python)"],
        "docs": n_docs, "bytes": n_bytes, "breakdown": breakdown,
    }

def build_stackexchange(manifest):
    out_p = os.path.join(DOM_DIR, "03_stackexchange.txt")
    target = TARGETS["03_stackexchange"]
    shards = [10, 20, 35]
    per_shard_cap = target // len(shards) + 120 * MB
    n_bytes = 0
    n_docs = 0
    sites_seen = {}
    code_sft_pool = []
    math_sft_pool = []
    code_sites = ("stackoverflow", "codereview", "softwareengineering", "cs.stackexchange", "unix.stackexchange", "superuser", "dba.stackexchange", "serverfault", "programmers")
    math_sites = ("math.stackexchange", "mathoverflow", "physics.stackexchange", "stats.stackexchange", "chemistry.stackexchange", "engineering.stackexchange")

    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        for i in shards:
            if n_bytes >= target:
                break
            gp = os.path.join(RAW_DIR, f"se_{i:04d}.json.gz")
            if not os.path.exists(gp):
                continue
            sb = 0
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if sb >= per_shard_cap or n_bytes >= target:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    d = norm_text(obj.get("text") or "")
                    if len(d) < 300 or len(d) > 20000:
                        continue
                    b = write_doc(fp, d)
                    sb += b
                    n_bytes += b
                    n_docs += 1
                    meta = obj.get("meta") or obj.get("metadata") or {}
                    site = (meta.get("site") or "").lower()
                    if site:
                        sites_seen[site] = sites_seen.get(site, 0) + 1
                    # Collect human Q&A pairs for modular SFT
                    is_code = any(k in site for k in code_sites)
                    is_math = any(k in site for k in math_sites)
                    if (is_code and len(code_sft_pool) < 30000) or (is_math and len(math_sft_pool) < 25000):
                        parts = [p.strip() for p in d.split("\n\n") if p.strip()]
                        if len(parts) >= 2:
                            q = parts[0]
                            a = "\n\n".join(parts[1:2])
                            if 30 <= len(q) <= 1000 and 50 <= len(a) <= 1600 and len(q) + len(a) <= 2200 and not REFUSAL_RE.search(a):
                                blk = f"User: {q}\nAssistant: {a}"
                                if is_code:
                                    code_sft_pool.append(blk)
                                elif is_math:
                                    math_sft_pool.append(blk)
            print(f"[SE]    se_{i:04d} | shard={sb/MB:.1f} MB total={n_bytes/GB:.3f} GB code_qa={len(code_sft_pool)} math_qa={len(math_sft_pool)}", flush=True)

    top_sites = sorted(sites_seen.items(), key=lambda kv: -kv[1])[:15]
    print(f"[SE]    Top sites: {top_sites}", flush=True)
    manifest["domains"]["03_stackexchange"] = {
        "file": "domains/03_stackexchange.txt",
        "sources": ["common-pile/stackexchange_filtered shards 0010,0020,0035"],
        "docs": n_docs, "bytes": n_bytes, "top_sites": dict(top_sites),
    }
    return code_sft_pool, math_sft_pool

def build_math(manifest):
    import pyarrow.parquet as pq
    out_p = os.path.join(DOM_DIR, "04_math_stem.txt")
    target = TARGETS["04_math_stem"]
    owm_cap = int(1.4 * GB)
    n_bytes = 0
    n_docs = 0
    with open(out_p, "w", encoding="utf-8", newline="\n") as fp:
        # 1. open-web-math (pre-2023 web math!)
        owm_bytes = 0
        for i in [0, 20, 40, 60, 80, 100]:
            if owm_bytes >= owm_cap or n_bytes >= target:
                break
            sp = os.path.join(RAW_DIR, f"owm_{i}.parquet")
            if not os.path.exists(sp):
                continue
            pf = pq.ParquetFile(sp)
            for rg in range(pf.num_row_groups):
                if owm_bytes >= owm_cap or n_bytes >= target:
                    break
                tbl = pf.read_row_group(rg, columns=["text"])
                for tx in tbl.column("text").to_pylist():
                    d = norm_text(tx or "")
                    if len(d) < 300 or len(d) > 20000:
                        continue
                    b = write_doc(fp, d)
                    owm_bytes += b
                    n_bytes += b
                    n_docs += 1
                    if owm_bytes >= owm_cap or n_bytes >= target:
                        break
        print(f"[MATH]  open-web-math | owm={owm_bytes/GB:.3f} GB", flush=True)

        # 2. finemath-4plus (prefer pre-2023 crawls first, then score>=4 fill)
        fm_shards = [0, 12, 24, 36, 48]
        for pass_pre23 in [True, False]:
            if n_bytes >= target:
                break
            for i in fm_shards:
                if n_bytes >= target:
                    break
                sp = os.path.join(RAW_DIR, f"finemath_{i}.parquet")
                if not os.path.exists(sp):
                    continue
                pf = pq.ParquetFile(sp)
                cols = ["text"]
                has_crawl = "crawl" in pf.schema_arrow.names
                has_sc = "int_score" in pf.schema_arrow.names
                if has_crawl:
                    cols.append("crawl")
                if has_sc:
                    cols.append("int_score")
                for rg in range(pf.num_row_groups):
                    if n_bytes >= target:
                        break
                    tbl = pf.read_row_group(rg, columns=cols)
                    texts = tbl.column("text").to_pylist()
                    crawls = tbl.column("crawl").to_pylist() if has_crawl else [""] * len(texts)
                    scores = tbl.column("int_score").to_pylist() if has_sc else [4] * len(texts)
                    for tx, cr, sc in zip(texts, crawls, scores):
                        if sc is not None and sc < 4:
                            continue
                        is_pre23 = False
                        if isinstance(cr, str) and cr:
                            m = re.search(r"20\d\d", cr)
                            if m and int(m.group(0)) <= 2022:
                                is_pre23 = True
                        if pass_pre23 and has_crawl and not is_pre23:
                            continue
                        if not pass_pre23 and has_crawl and is_pre23:
                            continue
                        d = norm_text(tx or "")
                        if len(d) < 300 or len(d) > 20000:
                            continue
                        n_bytes += write_doc(fp, d)
                        n_docs += 1
                        if n_bytes >= target:
                            break
            print(f"[MATH]  finemath pass_pre23={pass_pre23} | total={n_bytes/GB:.3f} GB", flush=True)
    manifest["domains"]["04_math_stem"] = {
        "file": "domains/04_math_stem.txt",
        "sources": ["open-web-math/open-web-math", "HuggingFaceTB/finemath (finemath-4plus, pre-2023 preferred)"],
        "docs": n_docs, "bytes": n_bytes,
    }

def chunk_long_doc(fp, text: str, max_chunks=6, seg_sz=12000) -> tuple:
    t = norm_text(text)
    if len(t) < 400:
        return 0, 0
    if len(t) <= seg_sz:
        return write_doc(fp, t), 1
    step = max(seg_sz, len(t) // max_chunks)
    nb = 0
    nd = 0
    for off in range(0, len(t), step):
        if nd >= max_chunks:
            break
        seg = t[off:off + seg_sz]
        if off > 0:
            nl = seg.find("\n\n")
            if 0 <= nl < 2000:
                seg = seg[nl:].strip()
        if len(seg) >= 600:
            nb += write_doc(fp, seg)
            nd += 1
    return nb, nd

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

        # Top up with common-pile/wikimedia_filtered (Wikibooks/Wikiversity/Wikisource/etc.)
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
                    # Harvest grounded Wiki RAG SFT pairs from Dec 2026 articles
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

    # 1. HuggingFaceH4/no_robots (100% human-written InstructGPT-style!)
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

    # 2. OpenAssistant/oasst2 (human multi-turn, non-synthetic, top-ranked)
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

    # 3. Cached Dolly-15K (100% human-written by Databricks employees)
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

    # 4. Grounded Dec-2026 Wikipedia RAG pairs + Shale identity turns
    gen.extend(rag_pairs)
    shale_turns = [
        "User: Who are you?\nAssistant: I am Shale, a compact ternary language model trained from scratch on a single desktop GPU.",
        "User: What architecture do you use?\nAssistant: I use a 1.58-bit ternary (T158) Transformer with RoPE, GQA, QKNorm, VRes, Logit Softcap, and Block Attention Residuals.",
        "User: What can you help with?\nAssistant: I can help with general questions, writing, summarization, math reasoning, and programming in Python, C, C++, JavaScript, Rust, and more.",
    ]
    for _ in range(12):
        gen.extend(shale_turns)

    # 5. Cached GSM8K (100% human-written math solutions)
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

    # 6. Cached WritingPrompts (100% human stories)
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
