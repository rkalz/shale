"""Shared constants, normalization, download, and chunking helpers for v7 base corpus prep."""

from __future__ import annotations

import os
import re
import subprocess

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
    *[
        (f"stack_edu_{i:04d}.json.gz",
         f"https://huggingface.co/datasets/common-pile/stackv2_edu_filtered/resolve/main/stack-edu-{i:04d}.json.gz")
        for i in [0, 20, 40, 60]
    ],
    *[
        (f"se_{i:04d}.json.gz",
         f"https://huggingface.co/datasets/common-pile/stackexchange_filtered/resolve/main/stackexchange-dolma-{i:04d}.json.gz")
        for i in [10, 20, 35]
    ],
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
    ("cp_wikimedia_0000.json.gz",
     "https://huggingface.co/datasets/common-pile/wikimedia_filtered/resolve/main/wikimedia-0000.json.gz"),
    *[
        (f"enwiki26_{i}.parquet",
         f"https://huggingface.co/datasets/wikimedia/structured-wikipedia/resolve/main/enwiki/data/enwiki_namespace_0_{i}.parquet")
        for i in [0, 10, 20, 30, 40, 50, 60, 70]
    ],
    ("cp_arxiv_0000.json.gz",
     "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0000.json.gz"),
    ("cp_arxiv_0004.json.gz",
     "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0004.json.gz"),
    ("cp_pes2o_00.jsonl.gz",
     "https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/peS2o/peS2o.chunk.00.jsonl.gz"),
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
