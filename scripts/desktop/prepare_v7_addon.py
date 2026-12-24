#!/usr/bin/env python3
"""Addon for v7 human-curated corpus on F:\\shale-data\\v7:
  --stage1: Download everyday/how-to + RC/science sources into raw_addon/ and
            build domains/09_everyday_howto.txt (~2.8 GB). Safe to run alongside
            prepare_v7_corpus.py (never touches domains/01..08, sft/, or manifest.json).
  --stage2: After prepare_v7_corpus.py finishes: inspect 03_stackexchange top_sites,
            add SQuAD v2 (w/ unanswerable abstention) & SciQ to SFT, re-interleave
            all 9 domains into pretrain_v7_base.txt, and update manifest.json.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

LEGACY_DATA = "/mnt/f/shale-data"
V7_DIR = "/mnt/f/shale-data/v7"
RAW_ADDON = os.path.join(V7_DIR, "raw_addon")
DOM_DIR = os.path.join(V7_DIR, "domains")
SFT_DIR = os.path.join(V7_DIR, "sft")

GB = 1024 * 1024 * 1024
MB = 1024 * 1024

DOMAIN_ORDER = [
    "01_web_edu",
    "02_code",
    "03_stackexchange",
    "04_math_stem",
    "05_textbooks_oer",
    "06_wikipedia_2026",
    "07_papers",
    "08_books",
    "09_everyday_howto",
]

PROSE_DOMAINS = {"01_web_edu", "06_wikipedia_2026", "08_books", "09_everyday_howto"}
STEM_DOMAINS = {"02_code", "03_stackexchange", "04_math_stem", "05_textbooks_oer", "07_papers"}

PRACTICAL_SE_KEYS = (
    "cooking", "diy", "bicycles", "english", "money", "gardening", "fitness",
    "history", "travel", "music", "movies", "parenting", "pets", "academia",
    "workplace", "lifehacks", "sports", "outdoors", "woodworking", "mechanics",
    "homeimprovement", "interpersonal", "literature", "scifi", "gaming",
)

ADDON_DOWNLOADS = [
    # Pre-2023 filtered general human web (everyday advice, DIY, modern prose)
    *[
        (f"dclm_0{i}.jsonl.zst",
         f"https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0/resolve/main/global-shard_01_of_10/local-shard_0_of_10/shard_0000000{i}_processed.jsonl.zst")
        for i in range(7)
    ],
    # Common Pile Comma: CC-BY human lectures/tutorials (youtube), news, foodista
    *[
        (f"cp_youtube_{i:02d}.jsonl.gz",
         f"https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/youtube/youtube.chunk.{i:02d}.jsonl.gz")
        for i in [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48]
    ],
    *[
        (f"cp_news_{i:02d}.jsonl.gz",
         f"https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/news/news.chunk.{i:02d}.jsonl.gz")
        for i in range(64)
    ],
    *[
        (f"cp_foodista_{i:02d}.jsonl.gz",
         f"https://huggingface.co/datasets/common-pile/comma_v0.1_training_dataset/resolve/main/foodista/foodista.chunk.{i:02d}.jsonl.gz")
        for i in range(64)
    ],
    # Simple English Wikipedia (accessible everyday definitions & concepts)
    ("wiki_simple.parquet",
     "https://huggingface.co/api/datasets/wikimedia/wikipedia/parquet/20231101.simple/train/0.parquet"),
    # Early StackExchange shards for non-tech practical sites
    ("se_0001.json.gz",
     "https://huggingface.co/datasets/common-pile/stackexchange_filtered/resolve/main/stackexchange-dolma-0001.json.gz"),
    ("se_0002.json.gz",
     "https://huggingface.co/datasets/common-pile/stackexchange_filtered/resolve/main/stackexchange-dolma-0002.json.gz"),
    ("se_0004.json.gz",
     "https://huggingface.co/datasets/common-pile/stackexchange_filtered/resolve/main/stackexchange-dolma-0004.json.gz"),
    ("se_0005.json.gz",
     "https://huggingface.co/datasets/common-pile/stackexchange_filtered/resolve/main/stackexchange-dolma-0005.json.gz"),
    # Human RC & Science SFT datasets
    ("sft_squad_v2.parquet",
     "https://huggingface.co/api/datasets/rajpurkar/squad_v2/parquet/squad_v2/train/0.parquet"),
    ("sft_sciq.parquet",
     "https://huggingface.co/api/datasets/allenai/sciq/parquet/default/train/0.parquet"),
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

HAS_ARIA2 = shutil.which("aria2c") is not None
HAS_ZSTD = shutil.which("zstd") is not None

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

def write_doc(fp, doc: str) -> int:
    chunk = doc + "\n<|endoftext|>\n"
    fp.write(chunk)
    return len(chunk.encode("utf-8"))

def dl_one(name: str, url: str) -> tuple:
    dst = os.path.join(RAW_ADDON, name)
    if os.path.exists(dst) and os.path.getsize(dst) > 100:
        return (name, "CACHE", os.path.getsize(dst))
    if HAS_ARIA2 and not name.startswith(("cp_news_", "cp_foodista_")):
        rc = subprocess.call([
            "aria2c", "-x", "4", "-s", "4", "-k", "1M", "--continue=true",
            "--max-tries=4", "--retry-wait=2", "--console-log-level=error",
            "--summary-interval=0", "-d", RAW_ADDON, "-o", name, url,
        ])
        if rc == 0 and os.path.exists(dst) and os.path.getsize(dst) >= 50:
            return (name, "ARIA2", os.path.getsize(dst))
        # Fall through to curl cleanup/retry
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
    return titles

def iter_zst_lines(path: str):
    if HAS_ZSTD:
        proc = subprocess.Popen(
            ["zstd", "-dc", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        try:
            for raw in proc.stdout:
                yield raw.decode("utf-8", errors="ignore")
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                pass
    else:
        import io
        import zstandard as zstd
        dctx = zstd.ZstdDecompressor()
        with open(path, "rb") as fh:
            with dctx.stream_reader(fh) as reader:
                txt = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                for ln in txt:
                    yield ln

def build_everyday_howto():
    import pyarrow.parquet as pq
    out_p = os.path.join(DOM_DIR, "09_everyday_howto.txt")
    excl_titles = load_excluded_wiki_titles()

    dclm_cap = int(1.60 * GB)
    yt_cap = int(0.60 * GB)
    nf_cap = int(0.20 * GB)
    simp_cap = int(0.20 * GB)
    se_cap = int(0.30 * GB)

    total_bytes = 0
    total_docs = 0
    breakdown = {}
    se_sites = {}

    tmp_p = out_p + ".tmp"
    with open(tmp_p, "w", encoding="utf-8", newline="\n") as fp:
        # 1. DCLM-baseline-1.0 (pre-2023 everyday human web prose)
        b_cnt = d_cnt = 0
        for i in range(7):
            if b_cnt >= dclm_cap:
                break
            zp = os.path.join(RAW_ADDON, f"dclm_0{i}.jsonl.zst")
            if not os.path.exists(zp):
                continue
            for ln in iter_zst_lines(zp):
                if b_cnt >= dclm_cap:
                    break
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                d = norm_text(obj.get("text") or "")
                if len(d) < 300 or len(d) > 14000:
                    continue
                if GEO_STUB_RE.search(d[:300]):
                    continue
                nb = write_doc(fp, d)
                b_cnt += nb
                d_cnt += 1
            print(f"[DCLM]  shard 0{i} | docs={d_cnt} mb={b_cnt/MB:.1f}", flush=True)
        breakdown["dclm_baseline"] = {"docs": d_cnt, "bytes": b_cnt}
        total_bytes += b_cnt
        total_docs += d_cnt

        # 2. Common Pile Comma YouTube (CC-BY human lectures/tutorials)
        b_cnt = d_cnt = 0
        for i in [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48]:
            if b_cnt >= yt_cap:
                break
            gp = os.path.join(RAW_ADDON, f"cp_youtube_{i:02d}.jsonl.gz")
            if not os.path.exists(gp):
                continue
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if b_cnt >= yt_cap:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    d = norm_text(obj.get("text") or "")
                    if len(d) < 300 or len(d) > 16000:
                        continue
                    nb = write_doc(fp, d)
                    b_cnt += nb
                    d_cnt += 1
            print(f"[YT]    chunk {i:02d} | docs={d_cnt} mb={b_cnt/MB:.1f}", flush=True)
        breakdown["comma_youtube"] = {"docs": d_cnt, "bytes": b_cnt}
        total_bytes += b_cnt
        total_docs += d_cnt

        # 3. Common Pile Comma news + foodista
        b_cnt = d_cnt = 0
        for prefix in ["cp_news", "cp_foodista"]:
            for i in range(64):
                if b_cnt >= nf_cap:
                    break
                gp = os.path.join(RAW_ADDON, f"{prefix}_{i:02d}.jsonl.gz")
                if not os.path.exists(gp):
                    continue
                with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                    for ln in f:
                        if b_cnt >= nf_cap:
                            break
                        ln = ln.strip()
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        d = norm_text(obj.get("text") or "")
                        if len(d) < 250 or len(d) > 16000:
                            continue
                        nb = write_doc(fp, d)
                        b_cnt += nb
                        d_cnt += 1
        print(f"[NF]    news+foodista | docs={d_cnt} mb={b_cnt/MB:.1f}", flush=True)
        breakdown["comma_news_foodista"] = {"docs": d_cnt, "bytes": b_cnt}
        total_bytes += b_cnt
        total_docs += d_cnt

        # 4. Simple English Wikipedia
        b_cnt = d_cnt = 0
        sp = os.path.join(RAW_ADDON, "wiki_simple.parquet")
        if os.path.exists(sp):
            pf = pq.ParquetFile(sp)
            for rg in range(pf.num_row_groups):
                if b_cnt >= simp_cap:
                    break
                tbl = pf.read_row_group(rg, columns=["title", "text"])
                for ti, tx in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist()):
                    if (ti or "").strip().lower() in excl_titles:
                        continue
                    body = norm_text(tx or "")
                    if len(body) < 250 or GEO_STUB_RE.search(body[:300]):
                        continue
                    d = f"= {ti.strip()} =\n\n{body}" if ti else body
                    nb = write_doc(fp, d)
                    b_cnt += nb
                    d_cnt += 1
                    if b_cnt >= simp_cap:
                        break
        print(f"[SIMP]  simple_wiki | docs={d_cnt} mb={b_cnt/MB:.1f}", flush=True)
        breakdown["wikipedia_simple"] = {"docs": d_cnt, "bytes": b_cnt}
        total_bytes += b_cnt
        total_docs += d_cnt

        # 5. Practical non-tech StackExchange from early shards 0001, 0002, 0004, 0005
        b_cnt = d_cnt = 0
        for si in ["0001", "0002", "0004", "0005"]:
            if b_cnt >= se_cap:
                break
            gp = os.path.join(RAW_ADDON, f"se_{si}.json.gz")
            if not os.path.exists(gp):
                continue
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if b_cnt >= se_cap:
                        break
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    meta = obj.get("meta") or obj.get("metadata") or {}
                    site = (meta.get("site") or "").lower()
                    if not any(k in site for k in PRACTICAL_SE_KEYS):
                        continue
                    d = norm_text(obj.get("text") or "")
                    if len(d) < 250 or len(d) > 16000:
                        continue
                    nb = write_doc(fp, d)
                    b_cnt += nb
                    d_cnt += 1
                    se_sites[site] = se_sites.get(site, 0) + 1
            print(f"[SEP]   se_{si} | docs={d_cnt} mb={b_cnt/MB:.1f}", flush=True)
        top_se = dict(sorted(se_sites.items(), key=lambda kv: -kv[1])[:20])
        print(f"[SEP]   Top practical sites: {top_se}", flush=True)
        breakdown["stackexchange_practical"] = {"docs": d_cnt, "bytes": b_cnt, "top_sites": top_se}
        total_bytes += b_cnt
        total_docs += d_cnt

    os.replace(tmp_p, out_p)
    stats = {
        "file": "domains/09_everyday_howto.txt",
        "sources": [
            "mlfoundations/dclm-baseline-1.0 (shards 0..4, pre-2023 everyday web)",
            "common-pile/comma youtube (chunks 00,16,32,48) + news + foodista",
            "wikimedia/wikipedia 20231101.simple",
            "common-pile/stackexchange_filtered practical non-tech sites (shards 0001,0004)",
        ],
        "docs": total_docs,
        "bytes": total_bytes,
        "breakdown": breakdown,
    }
    stats_p = os.path.join(V7_DIR, "addon_09_stats.json")
    with open(stats_p, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[DONE]  Stage 1 wrote {out_p}: {total_docs} docs ({total_bytes/GB:.3f} GB)", flush=True)

def stage1():
    t0 = time.time()
    os.makedirs(RAW_ADDON, exist_ok=True)
    os.makedirs(DOM_DIR, exist_ok=True)
    print(f"[ADDON] Stage 1 downloading/checking {len(ADDON_DOWNLOADS)} files (aria2c={HAS_ARIA2}, zstd={HAS_ZSTD}) ...", flush=True)
    fails = []
    tot_dl = 0
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(dl_one, nm, url): nm for nm, url in ADDON_DOWNLOADS}
        for fut in as_completed(futs):
            nm, st, sz = fut.result()
            tot_dl += sz
            done_cnt += 1
            if not (nm.startswith(("cp_news_", "cp_foodista_")) and st in ("DONE", "CACHE") and done_cnt % 16 != 0):
                print(f"  [{st:7s}] ({done_cnt:3d}/{len(ADDON_DOWNLOADS)}) {nm:28s} {sz/MB:7.1f} MB", flush=True)
            if st.startswith("FAIL"):
                fails.append((nm, st))
    if fails:
        print(f"[WARN]  {len(fails)} addon downloads failed: {fails[:15]}", flush=True)
    print(f"[ADDON] Downloaded/checked addon pool: {tot_dl/GB:.2f} GB ({time.time()-t0:.1f}s)", flush=True)
    build_everyday_howto()
    print(f"[ADDON] Stage 1 complete in {(time.time()-t0)/60:.1f} min", flush=True)

def ok_pair(u: str, a: str, max_chars=2400) -> bool:
    if not u or not a or len(u) < 4 or len(a) < 8:
        return False
    if len(u) + len(a) > max_chars or REFUSAL_RE.search(a):
        return False
    return True

def load_sft_blocks(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    return [b.strip() for b in raw.split("\n\n") if b.strip().startswith("User:") and "\nAssistant:" in b]

def write_sft_blocks(path: str, blocks: list):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for b in blocks:
            f.write(b + "\n\n")
    os.replace(tmp, path)

def stage2():
    import pyarrow.parquet as pq
    t0 = time.time()
    mp = os.path.join(V7_DIR, "manifest.json")
    if not os.path.exists(mp):
        raise RuntimeError(f"Missing {mp} — wait for prepare_v7_corpus.py to finish first!")
    with open(mp, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # 1. Inspect 03_stackexchange top_sites
    se_info = manifest.get("domains", {}).get("03_stackexchange", {})
    print(f"[AUDIT] 03_stackexchange top_sites: {se_info.get('top_sites', {})}", flush=True)

    # 2. Build sft_rc_science.txt from SQuAD v2 (answerable + unanswerable) & SciQ
    rng = random.Random(202609)
    rc_ans = []
    rc_unans = []
    sq_p = os.path.join(RAW_ADDON, "sft_squad_v2.parquet")
    if os.path.exists(sq_p):
        tbl = pq.read_table(sq_p, columns=["context", "question", "answers"])
        for ctx, q, ans in zip(tbl.column("context").to_pylist(),
                               tbl.column("question").to_pylist(),
                               tbl.column("answers").to_pylist()):
            ctx = norm_text(ctx or "")
            q = norm_text(q or "")
            texts = (ans or {}).get("text") if isinstance(ans, dict) else []
            if not ctx or not q:
                continue
            u = f"Context: {ctx}\n\nQuestion: {q}"
            if texts and len(texts) > 0 and texts[0].strip():
                a = norm_text(texts[0])
                if ok_pair(u, a, 2200):
                    rc_ans.append(f"User: {u}\nAssistant: {a}")
            else:
                a = "The provided context does not contain enough information to answer this question."
                if ok_pair(u, a, 2200):
                    rc_unans.append(f"User: {u}\nAssistant: {a}")
    rng.shuffle(rc_ans)
    rng.shuffle(rc_unans)
    squad_sel = rc_ans[:12500] + rc_unans[:5500]
    print(f"[SFT]   squad_v2 selected={len(squad_sel)} (ans={min(12500, len(rc_ans))} unans={min(5500, len(rc_unans))})", flush=True)

    sciq_blocks = []
    sc_p = os.path.join(RAW_ADDON, "sft_sciq.parquet")
    if os.path.exists(sc_p):
        tbl = pq.read_table(sc_p, columns=["question", "distractor1", "distractor2", "distractor3", "correct_answer", "support"])
        for q, d1, d2, d3, ca, sup in zip(
            tbl.column("question").to_pylist(),
            tbl.column("distractor1").to_pylist(),
            tbl.column("distractor2").to_pylist(),
            tbl.column("distractor3").to_pylist(),
            tbl.column("correct_answer").to_pylist(),
            tbl.column("support").to_pylist(),
        ):
            q = norm_text(q or "")
            ca = norm_text(ca or "")
            sup = norm_text(sup or "")
            if not q or not ca:
                continue
            # Mix ~50% passage-grounded science QA and ~50% multiple-choice with explanation
            if sup and rng.random() < 0.55:
                u = f"Context: {sup}\n\nQuestion: {q}"
                a = f"{ca}"
            else:
                opts = [norm_text(x or "") for x in [ca, d1, d2, d3] if x and str(x).strip()]
                rng.shuffle(opts)
                letters = ["A", "B", "C", "D"]
                opt_str = "\n".join(f"{letters[k]}) {opts[k]}" for k in range(len(opts)))
                ans_l = letters[opts.index(ca)] if ca in opts else ""
                u = f"{q}\n{opt_str}"
                if sup and len(sup) <= 900:
                    a = f"{ans_l}) {ca}\n\nExplanation: {sup}" if ans_l else f"{ca}\n\nExplanation: {sup}"
                else:
                    a = f"{ans_l}) {ca}" if ans_l else ca
            if ok_pair(u, a, 2200):
                sciq_blocks.append(f"User: {u}\nAssistant: {a}")
    rng.shuffle(sciq_blocks)
    print(f"[SFT]   sciq selected={len(sciq_blocks)}", flush=True)

    rc_sci = squad_sel + sciq_blocks
    rng.shuffle(rc_sci)
    write_sft_blocks(os.path.join(SFT_DIR, "sft_rc_science.txt"), rc_sci)

    # Merge into sft_general.txt & rebuild sft_v7_balanced.txt
    gen = load_sft_blocks(os.path.join(SFT_DIR, "sft_general.txt"))
    # Avoid duplicate append if stage2 re-run
    gen_orig_count = len(gen)
    gen_set = set(gen[:50000])
    added_rc = [b for b in rc_sci if b not in gen_set]
    gen_merged = gen + added_rc
    rng.shuffle(gen_merged)
    write_sft_blocks(os.path.join(SFT_DIR, "sft_general.txt"), gen_merged)

    code_sft = load_sft_blocks(os.path.join(SFT_DIR, "sft_code.txt"))
    math_sft = load_sft_blocks(os.path.join(SFT_DIR, "sft_math.txt"))
    writ_sft = load_sft_blocks(os.path.join(SFT_DIR, "sft_writing.txt"))
    rng.shuffle(gen)
    rng.shuffle(code_sft)
    rng.shuffle(math_sft)
    rng.shuffle(writ_sft)

    bal = (
        gen[:18000]
        + rc_sci[:14000]
        + code_sft[:14000]
        + math_sft[:10000]
        + writ_sft[:8000]
    )
    rng.shuffle(bal)
    write_sft_blocks(os.path.join(SFT_DIR, "sft_v7_balanced.txt"), bal)

    manifest["sft"]["squad_v2"] = len(squad_sel)
    manifest["sft"]["squad_v2_unanswerable"] = min(5500, len(rc_unans))
    manifest["sft"]["sciq"] = len(sciq_blocks)
    manifest["sft"]["sft_rc_science"] = len(rc_sci)
    manifest["sft"]["sft_general_pre_addon"] = gen_orig_count
    manifest["sft"]["sft_general"] = len(gen_merged)
    manifest["sft"]["sft_v7_balanced"] = len(bal)
    print(f"[SFT]   Rebuilt sft_general={len(gen_merged)} (added {len(added_rc)} RC/Sci), sft_v7_balanced={len(bal)}", flush=True)

    # 3. Register 09_everyday_howto.txt & re-interleave ALL 9 domains into pretrain_v7_base.txt
    stats_p = os.path.join(V7_DIR, "addon_09_stats.json")
    if os.path.exists(stats_p):
        with open(stats_p, "r", encoding="utf-8") as f:
            manifest["domains"]["09_everyday_howto"] = json.load(f)

    n_buckets = 32
    rng_mix = random.Random(202609)
    bpaths = [os.path.join(V7_DIR, f".tmp_v7_b{i:02d}.txt") for i in range(n_buckets)]
    bfps = [open(p, "w", encoding="utf-8", newline="\n") for p in bpaths]
    total_docs = 0
    total_bytes = 0
    delim = "<|endoftext|>"

    for name in DOMAIN_ORDER:
        dp = os.path.join(DOM_DIR, f"{name}.txt")
        if not os.path.exists(dp):
            print(f"[WARN]  Missing domain shard {dp}", flush=True)
            continue
        cur = []
        d_docs = 0
        d_bytes = 0
        with open(dp, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.strip() == delim:
                    if cur:
                        chunk = "".join(cur) + delim + "\n"
                        cb = len(chunk.encode("utf-8"))
                        bfps[rng_mix.randrange(n_buckets)].write(chunk)
                        d_bytes += cb
                        total_bytes += cb
                        total_docs += 1
                        d_docs += 1
                        cur = []
                else:
                    cur.append(ln)
            if cur:
                chunk = "".join(cur) + delim + "\n"
                cb = len(chunk.encode("utf-8"))
                bfps[rng_mix.randrange(n_buckets)].write(chunk)
                d_bytes += cb
                total_bytes += cb
                total_docs += 1
                d_docs += 1
        if name in manifest["domains"]:
            manifest["domains"][name]["docs"] = d_docs
            manifest["domains"][name]["bytes"] = d_bytes
        print(f"[MIX]   Shuffled {name:18s}: {d_docs:7d} docs ({d_bytes/GB:.3f} GB)", flush=True)

    for fp in bfps:
        fp.close()

    out_p = os.path.join(V7_DIR, "pretrain_v7_base.txt")
    tmp_out = out_p + ".tmp"
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as out_f:
        for bp in bpaths:
            with open(bp, "r", encoding="utf-8") as in_f:
                while True:
                    blk = in_f.read(16 * MB)
                    if not blk:
                        break
                    out_f.write(blk)
            os.remove(bp)
    os.replace(tmp_out, out_p)

    prose_bytes = 0
    stem_bytes = 0
    for k, v in manifest["domains"].items():
        v["pct"] = round(100.0 * v["bytes"] / max(1, total_bytes), 2)
        if k in PROSE_DOMAINS:
            prose_bytes += v["bytes"]
        elif k in STEM_DOMAINS:
            stem_bytes += v["bytes"]

    manifest["pretrain_v7_base"] = {"file": "pretrain_v7_base.txt", "docs": total_docs, "bytes": total_bytes}
    manifest["split_summary"] = {
        "prose_everyday_wiki_books_pct": round(100.0 * prose_bytes / max(1, total_bytes), 2),
        "code_se_math_textbooks_papers_pct": round(100.0 * stem_bytes / max(1, total_bytes), 2),
    }
    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    tmp_mp = mp + ".tmp"
    with open(tmp_mp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.replace(tmp_mp, mp)

    print(f"[DONE]  Stage 2 complete in {(time.time()-t0)/60:.1f} min | total={total_bytes/GB:.3f} GB ({total_docs} docs)", flush=True)
    print(f"[SPLIT] Prose/Everyday/Wiki/Books={manifest['split_summary']['prose_everyday_wiki_books_pct']:.2f}% | Code/SE/Math/OER/Papers={manifest['split_summary']['code_se_math_textbooks_papers_pct']:.2f}%", flush=True)
    for k in DOMAIN_ORDER:
        if k in manifest["domains"]:
            v = manifest["domains"][k]
            print(f"   {k:18s}: {v['bytes']/GB:5.3f} GB ({v['pct']:5.2f}%) | {v['docs']:8d} docs", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", action="store_true")
    ap.add_argument("--stage2", action="store_true")
    args = ap.parse_args()
    if args.stage1:
        stage1()
    if args.stage2:
        stage2()
    if not args.stage1 and not args.stage2:
        ap.error("Specify --stage1 and/or --stage2")

if __name__ == "__main__":
    main()
