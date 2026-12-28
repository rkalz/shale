#!/usr/bin/env python3
"""Mine 3 high-signal human/public-domain slices from already-cached local archives.

Zero downloads, zero AI-generated text, zero val/eval leaks:
  - Slice A: Medicine & Biomedicine (`23_medicine_biomed.txt` ~180 MB + `rag_medicine_biomed.txt` ~10 MB)
  - Slice B: Economics, Finance & Hard Sciences (`24_econ_finance_stem.txt` ~160 MB + `rag_econ_finance.txt` ~8 MB)
             + Law SE (`law.stackexchange.com` -> appended/deduped into `22_us_law.txt` & `rag_us_law.txt`)
  - Slice C: Expanded AST-safe unit-tested Python RLVR (`python_rlvr_expanded.jsonl` 5,500 -> ~15,000+)
"""

from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.mine_raw_domains import (  # noqa: E402, F401
    DATA_DIR,
    DOM_DIR,
    ECON_FIN_STEM_RE,
    ECON_STEM_SE_SITES,
    EVALS_DIR,
    LAW_SE_SITES,
    MB,
    MED_SE_SITES,
    OUT_ECON_DOM,
    OUT_ECON_RAG,
    OUT_LAW_DOM,
    OUT_LAW_RAG,
    OUT_MANIFEST,
    OUT_MED_DOM,
    OUT_MED_RAG,
    OUT_PY_RLVR,
    PYDEPS,
    RAW_ADDON,
    RAW_DIR,
    RAW_LLM,
    RAW_S23,
    REPO_ROOT,
    RLVR_DIR,
    V,
    V7_DIR,
    VAL_PATH,
    WORD_RE,
    WS_RE,
    build_val_eval_shingles,
    clean_doc,
    has_overlap,
    iter_gz_jsonl,
    log,
    make_rag_snippet,
    make_stdio_assert_tests,
    mine_arxiv_econ_stem,
    mine_slice_a_pubmed,
    mine_stackexchange_targeted,
    norm_key,
    sha256_file,
)


def expand_python_rlvr(exact_q: Set[str], grams: Set[Tuple[str, ...]], target_total: int = 15000) -> Dict[str, Any]:
    import pyarrow.parquet as pq  # type: ignore

    rows: List[Dict[str, Any]] = []
    seen_q: Set[str] = set()
    if OUT_PY_RLVR.exists():
        for ln in OUT_PY_RLVR.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
            except Exception:
                continue
            rows.append(rec)
            pk = norm_key(str(rec.get("prompt") or ""))[:120]
            if pk:
                seen_q.add(pk)
    base_n = len(rows)
    log(f"[PY-RLVR] Loaded {base_n:,} existing items from {OUT_PY_RLVR.name}")

    added_src: Dict[str, int] = collections.Counter()
    drop_leak = 0
    drop_unsafe = 0

    def try_add(src: str, pid: str, prompt: str, code: str, tests: List[str]) -> bool:
        nonlocal drop_leak, drop_unsafe
        if len(rows) >= target_total:
            return False
        if not prompt or not code or not tests:
            return False
        if len(prompt) < 30 or len(prompt) > 3500 or len(code) > 4000:
            return False
        pk = norm_key(prompt)[:120]
        if not pk or pk in seen_q:
            return False
        if pk in exact_q or has_overlap(prompt, grams):
            drop_leak += 1
            return False
        safe, _rsn = V.check_safe_ast(code)
        if not safe:
            drop_unsafe += 1
            return False
        seen_q.add(pk)
        rows.append({
            "id": pid,
            "source": src,
            "prompt": prompt.strip(),
            "test_imports": [],
            "test_list": tests[:5],
            "reference_code": code.strip(),
        })
        added_src[src] += 1
        return True

    taco_p = RAW_S23 / "taco_verified_train_0.parquet"
    if taco_p.exists() and len(rows) < target_total:
        log(f"[PY-RLVR] Scanning {taco_p.name} ...")
        pf = pq.ParquetFile(str(taco_p))
        for batch in pf.iter_batches(batch_size=1024):
            if len(rows) >= target_total:
                break
            for r_i, row in enumerate(batch.to_pylist()):
                if len(rows) >= target_total:
                    break
                q = str(row.get("question") or "").strip()
                sols_raw = row.get("solutions")
                io_raw = row.get("input_output")
                if not q or not sols_raw or not io_raw:
                    continue
                try:
                    sols = json.loads(sols_raw) if isinstance(sols_raw, str) else list(sols_raw)
                    io = json.loads(io_raw) if isinstance(io_raw, str) else dict(io_raw)
                except Exception:
                    continue
                if not sols or not isinstance(io, dict):
                    continue
                code = str(sols[0]).strip()
                ins = io.get("inputs") or []
                outs = io.get("outputs") or []
                fn_name = io.get("fn_name")
                tests: List[str] = []
                if fn_name and ins and outs:
                    for inp_args, exp_out in list(zip(ins, outs))[:4]:
                        try:
                            args_src = ", ".join(repr(a) for a in (inp_args if isinstance(inp_args, list) else [inp_args]))
                            tests.append(f"assert {fn_name}({args_src}) == {repr(exp_out)}")
                        except Exception:
                            pass
                elif ins and outs:
                    tests = make_stdio_assert_tests(ins, outs, max_tests=3)
                try_add("taco_verified", f"tacov_exp_{len(rows)}_{r_i}", q, code, tests)

    apps_p = RAW_S23 / "apps_train.jsonl"
    if apps_p.exists() and len(rows) < target_total:
        log(f"[PY-RLVR] Scanning {apps_p.name} ...")
        with apps_p.open("r", encoding="utf-8", errors="ignore") as f:
            for r_i, ln in enumerate(f):
                if len(rows) >= target_total:
                    break
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    continue
                diff = str(row.get("difficulty") or "").strip().lower()
                if diff not in ("introductory", "interview"):
                    continue
                q = str(row.get("question") or "").strip()
                sols_raw = row.get("solutions")
                io_raw = row.get("input_output")
                if not q or not sols_raw or not io_raw:
                    continue
                try:
                    sols = json.loads(sols_raw) if isinstance(sols_raw, str) else list(sols_raw)
                    io = json.loads(io_raw) if isinstance(io_raw, str) else dict(io_raw)
                except Exception:
                    continue
                if not sols or not isinstance(io, dict):
                    continue
                code = str(sols[0]).strip()
                ins = io.get("inputs") or []
                outs = io.get("outputs") or []
                fn_name = io.get("fn_name")
                tests = []
                if fn_name and ins and outs:
                    for inp_args, exp_out in list(zip(ins, outs))[:4]:
                        try:
                            args_src = ", ".join(repr(a) for a in (inp_args if isinstance(inp_args, list) else [inp_args]))
                            tests.append(f"assert {fn_name}({args_src}) == {repr(exp_out)}")
                        except Exception:
                            pass
                elif ins and outs:
                    tests = make_stdio_assert_tests(ins, outs, max_tests=3)
                try_add(f"apps_{diff}", f"apps_exp_{row.get('problem_id', r_i)}", q, code, tests)

    cc_p = RAW_S23 / "cc_open-thoughts_CodeContests_0.parquet"
    if cc_p.exists() and len(rows) < target_total:
        log(f"[PY-RLVR] Scanning {cc_p.name} ...")
        pf = pq.ParquetFile(str(cc_p))
        for batch in pf.iter_batches(batch_size=1024):
            if len(rows) >= target_total:
                break
            for r_i, row in enumerate(batch.to_pylist()):
                if len(rows) >= target_total:
                    break
                q = str(row.get("description") or "").strip()
                sols = row.get("solutions") or {}
                pub = row.get("public_tests") or {}
                if not isinstance(sols, dict) or not isinstance(pub, dict):
                    continue
                langs = sols.get("language") or []
                codes = sols.get("solution") or []
                py_code = ""
                for lg, cd in zip(langs, codes):
                    if str(lg) in ("3", "PYTHON3", "python3", "python"):
                        py_code = str(cd).strip()
                        break
                tests = make_stdio_assert_tests(pub.get("input") or [], pub.get("output") or [], max_tests=3)
                if py_code:
                    try_add("code_contests", f"cc_exp_{len(rows)}_{r_i}", q, py_code, tests)

    RLVR_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PY_RLVR.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    log(f"[PY-RLVR] Wrote {OUT_PY_RLVR}: {base_n:,} -> {len(rows):,} (+{len(rows)-base_n:,}) | added={dict(added_src)} | drop_leak={drop_leak} drop_unsafe={drop_unsafe}")
    return {
        "base_count": base_n,
        "total_count": len(rows),
        "added_count": len(rows) - base_n,
        "added_by_source": dict(added_src),
        "drop_leak": drop_leak,
        "drop_unsafe": drop_unsafe,
        "bytes": OUT_PY_RLVR.stat().st_size,
        "sha256": sha256_file(OUT_PY_RLVR),
    }


def main() -> int:
    t0 = time.time()
    exact_q, grams = build_val_eval_shingles()
    log(f"[MINE] Loaded exact_q={len(exact_q):,} shingles={len(grams):,} (step=4)")

    med_dom, med_rag, med_drop = mine_slice_a_pubmed(grams, target_mb=150.0, rag_mb=10.0)
    se_res = mine_stackexchange_targeted(grams, med_dom, med_rag, econ_cap_mb=70.0, law_cap_mb=15.0)
    econ_dom: List[str] = se_res["econ_dom"]
    econ_rag: List[str] = se_res["econ_rag"]
    arx_added, econ_total_b, arx_drop = mine_arxiv_econ_stem(grams, econ_dom, econ_rag, target_total_mb=160.0, rag_cap_mb=8.0)

    OUT_MED_DOM.write_text("\n\n".join(med_dom) + "\n\n", encoding="utf-8")
    OUT_MED_RAG.write_text("\n\n".join(med_rag) + "\n\n", encoding="utf-8")
    OUT_ECON_DOM.write_text("\n\n".join(econ_dom) + "\n\n", encoding="utf-8")
    OUT_ECON_RAG.write_text("\n\n".join(econ_rag) + "\n\n", encoding="utf-8")

    law_dom_existing = [b.strip() for b in OUT_LAW_DOM.read_text(encoding="utf-8", errors="ignore").split("\n\n") if b.strip()] if OUT_LAW_DOM.exists() else []
    law_rag_existing = [b.strip() for b in OUT_LAW_RAG.read_text(encoding="utf-8", errors="ignore").split("\n\n") if b.strip()] if OUT_LAW_RAG.exists() else []
    seen_ld = {norm_key(b[:160]) for b in law_dom_existing}
    seen_lr = {norm_key(b[:160]) for b in law_rag_existing}
    law_added_d = 0
    law_added_r = 0
    for b in se_res["law_dom"]:
        k = norm_key(b[:160])
        if k not in seen_ld:
            law_dom_existing.append(b)
            seen_ld.add(k)
            law_added_d += 1
    for b in se_res["law_rag"]:
        k = norm_key(b[:160])
        if k not in seen_lr:
            law_rag_existing.append(b)
            seen_lr.add(k)
            law_added_r += 1
    OUT_LAW_DOM.write_text("\n\n".join(law_dom_existing) + "\n\n", encoding="utf-8")
    OUT_LAW_RAG.write_text("\n\n".join(law_rag_existing) + "\n\n", encoding="utf-8")

    rlvr_info = expand_python_rlvr(exact_q, grams, target_total=15000)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "strictly human/public-domain/CC-BY-SA from local cached archives; zero downloads; zero AI text; zero eval/val leaks",
        "medicine_biomed": {
            "domain_file": str(OUT_MED_DOM),
            "domain_blocks": len(med_dom),
            "domain_bytes": OUT_MED_DOM.stat().st_size,
            "domain_sha256": sha256_file(OUT_MED_DOM),
            "rag_file": str(OUT_MED_RAG),
            "rag_passages": len(med_rag),
            "rag_bytes": OUT_MED_RAG.stat().st_size,
            "rag_sha256": sha256_file(OUT_MED_RAG),
            "pubmed_drop_ov": med_drop,
            "se_added": se_res["med_se_added"],
        },
        "econ_finance_stem": {
            "domain_file": str(OUT_ECON_DOM),
            "domain_blocks": len(econ_dom),
            "domain_bytes": OUT_ECON_DOM.stat().st_size,
            "domain_sha256": sha256_file(OUT_ECON_DOM),
            "rag_file": str(OUT_ECON_RAG),
            "rag_passages": len(econ_rag),
            "rag_bytes": OUT_ECON_RAG.stat().st_size,
            "rag_sha256": sha256_file(OUT_ECON_RAG),
            "arxiv_added": arx_added,
            "arxiv_drop_ov": arx_drop,
            "total_econ_bytes": econ_total_b,
        },
        "law_se_append": {
            "added_dom": law_added_d,
            "added_rag": law_added_r,
            "domain_blocks_total": len(law_dom_existing),
            "domain_bytes_total": OUT_LAW_DOM.stat().st_size,
            "rag_passages_total": len(law_rag_existing),
            "rag_bytes_total": OUT_LAW_RAG.stat().st_size,
        },
        "se_site_counts": se_res["site_counts"],
        "se_drop_ov": se_res["drop_ov"],
        "python_rlvr": rlvr_info,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(
        f"[DONE] 23_med={OUT_MED_DOM.stat().st_size/MB:.1f} MB ({len(med_dom):,}) | "
        f"24_econ={OUT_ECON_DOM.stat().st_size/MB:.1f} MB ({len(econ_dom):,}) | "
        f"22_law={OUT_LAW_DOM.stat().st_size/MB:.1f} MB (+{law_added_d:,}) | "
        f"py_rlvr={rlvr_info['total_count']:,} (+{rlvr_info['added_count']:,}) in {manifest['elapsed_sec']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
