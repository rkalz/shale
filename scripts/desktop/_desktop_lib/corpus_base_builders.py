"""Base v7 corpus domain builders: web_edu, code, stackexchange, math_stem."""

from __future__ import annotations

import gzip
import json
import os
import re

from _desktop_lib.corpus_base_common import (
    DOM_DIR,
    GB,
    GEO_STUB_RE,
    LEGACY_RAW,
    MB,
    RAW_DIR,
    REFUSAL_RE,
    STACK_LANGS,
    TARGETS,
    is_clean_code,
    norm_code,
    norm_text,
    write_doc,
)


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
