#!/usr/bin/env python3
"""Mine 3 high-signal human/public-domain slices from already-cached local archives.

Zero downloads, zero AI-generated text, zero val/eval leaks:
  - Slice A: Medicine & Biomedicine (`23_medicine_biomed.txt` ~180 MB + `rag_medicine_biomed.txt` ~10 MB)
             from cached PubMed Central OA (`cp_pubmed_pubmed.chunk.{00,01}.jsonl.gz`)
             + medical/biology StackExchange (`medicalsciences`, `biology`, `health`).
  - Slice B: Economics, Finance & Hard Sciences (`24_econ_finance_stem.txt` ~160 MB + `rag_econ_finance.txt` ~8 MB)
             + Law SE (`law.stackexchange.com` -> appended/deduped into `22_us_law.txt` & `rag_us_law.txt`)
             from cached StackExchange (`se_*.json.gz`) + full-text arXiv (`arxiv-papers-*.json.gz`, `cp_arxiv_*.json.gz`).
  - Slice C: Expanded AST-safe unit-tested Python RLVR (`python_rlvr_expanded.jsonl` 5,500 -> ~15,000+)
             from cached `taco_verified_train_0.parquet`, `apps_train.jsonl`, and `cc_open-thoughts_CodeContests_0.parquet`.

Outputs:
  - /mnt/f/shale-data/v7/domains/23_medicine_biomed.txt
  - /mnt/f/shale-data/rag_medicine_biomed.txt
  - /mnt/f/shale-data/v7/domains/24_econ_finance_stem.txt
  - /mnt/f/shale-data/rag_econ_finance.txt
  - updated /mnt/f/shale-data/v7/domains/22_us_law.txt & /mnt/f/shale-data/rag_us_law.txt
  - updated /mnt/f/shale-data/rlvr/python_rlvr_expanded.jsonl
  - /mnt/f/shale-data/v7/local_raw_mine_manifest.json
"""

from __future__ import annotations

import collections
import gzip
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_DIR = V7_DIR / "raw"
RAW_ADDON = V7_DIR / "raw_addon"
RAW_LLM = V7_DIR / "raw_llm_research"
RAW_S23 = V7_DIR / "raw_stage2_3"
RLVR_DIR = DATA_DIR / "rlvr"
EVALS_DIR = DATA_DIR / "evals"
VAL_PATH = V7_DIR / "val_v7_balanced.txt"

PYDEPS = DATA_DIR / ".pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "rlvr"))
import verifiers as V  # noqa: E402

OUT_MED_DOM = DOM_DIR / "23_medicine_biomed.txt"
OUT_MED_RAG = DATA_DIR / "rag_medicine_biomed.txt"
OUT_ECON_DOM = DOM_DIR / "24_econ_finance_stem.txt"
OUT_ECON_RAG = DATA_DIR / "rag_econ_finance.txt"
OUT_LAW_DOM = DOM_DIR / "22_us_law.txt"
OUT_LAW_RAG = DATA_DIR / "rag_us_law.txt"
OUT_PY_RLVR = RLVR_DIR / "python_rlvr_expanded.jsonl"
OUT_MANIFEST = V7_DIR / "local_raw_mine_manifest.json"

MB = 1024 * 1024
WORD_RE = re.compile(r"[a-z0-9]+")
WS_RE = re.compile(r"[ \t\f\v]+")

MED_SE_SITES = {
    "medicalsciences.stackexchange.com",
    "biology.stackexchange.com",
    "health.stackexchange.com",
}
ECON_STEM_SE_SITES = {
    "economics.stackexchange.com",
    "money.stackexchange.com",
    "quant.stackexchange.com",
    "physics.stackexchange.com",
    "chemistry.stackexchange.com",
}
LAW_SE_SITES = {"law.stackexchange.com"}

ECON_FIN_STEM_RE = re.compile(
    r"\b("
    r"q-fin|econ\.|econometric|macroeconom|microeconom|monetary policy|fiscal policy|"
    r"central bank|interest rate|inflation|gdp|nash equilibrium|game theory|"
    r"black-scholes|stochastic calculus|option pricing|arbitrage|portfolio optimization|"
    r"sharpe ratio|value at risk|time series|cointegration|instrumental variable|"
    r"difference-in-differences|supply and demand|elasticity|marginal cost|"
    r"thermodynamics|entropy|enthalpy|quantum mechanics|schrodinger|hamiltonian|"
    r"wavefunction|relativity|electromagnetic|maxwell|navier-stokes|fluid dynamics|"
    r"organic chemistry|inorganic chemistry|spectroscopy|catalysis|stoichiometry|"
    r"crystal structure|semiconductor|superconductor|phonon|molecular orbital"
    r")\b",
    re.IGNORECASE,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(text: str) -> str:
    return " ".join(WORD_RE.findall(text.lower()))


def clean_doc(text: str, max_chars: int = 14000) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    t = WS_RE.sub(" ", t)
    t = re.sub(r"\n{2,}", "\n", t).strip()
    if len(t) > max_chars:
        cut = t.rfind(". ", int(max_chars * 0.7), max_chars)
        t = t[: cut + 1] if cut > 0 else t[:max_chars]
    return t.strip()


def make_rag_snippet(tag: str, doc: str, max_chars: int = 950) -> str:
    flat = WS_RE.sub(" ", doc.replace("\n", " ")).strip()
    if len(flat) > max_chars:
        cut = flat.rfind(". ", int(max_chars * 0.5), max_chars)
        flat = flat[: cut + 1] if cut > 0 else flat[:max_chars]
    return f"[{tag}] {flat}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(4 * MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def build_val_eval_shingles() -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    exact_q: Set[str] = set()
    grams: Set[Tuple[str, ...]] = set()
    files: List[Path] = []
    if VAL_PATH.exists():
        files.append(VAL_PATH)
    if EVALS_DIR.exists():
        files.extend(EVALS_DIR.rglob("*.jsonl"))
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if p.suffix == ".jsonl":
            for ln in txt.splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    continue
                for k in ("prompt", "question", "question_stem", "ctx", "problem"):
                    v = row.get(k)
                    if isinstance(v, str) and len(v) >= 24:
                        nk = norm_key(v)
                        if len(nk) >= 24:
                            exact_q.add(nk[:120])
        words = WORD_RE.findall(txt.lower())
        for i in range(0, max(0, len(words) - 15), 4):
            grams.add(tuple(words[i : i + 16]))
    return exact_q, grams


def has_overlap(text: str, grams: Set[Tuple[str, ...]]) -> bool:
    if not grams:
        return False
    words = WORD_RE.findall(text.lower())
    if len(words) < 16:
        return False
    for i in range(0, len(words) - 15, 4):
        if tuple(words[i : i + 16]) in grams:
            return True
    return False


def iter_gz_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                yield json.loads(ln)
            except Exception:
                continue


def make_stdio_assert_tests(inputs: List[str], outputs: List[str], max_tests: int = 3) -> List[str]:
    tests: List[str] = []
    for inp, out in list(zip(inputs, outputs))[:max_tests]:
        if inp is None or out is None:
            continue
        s_in = str(inp)
        s_out = str(out).strip()
        if len(s_in) > 2000 or len(s_out) > 1000 or not s_out:
            continue
        tests.append(f"__IO__::{json.dumps({'input': s_in, 'output': s_out})}")
    return tests


def mine_slice_a_pubmed(grams: Set[Tuple[str, ...]], target_mb: float = 180.0, rag_mb: float = 10.0) -> Tuple[List[str], List[str], int]:
    dom: List[str] = []
    rag: List[str] = []
    seen: Set[str] = set()
    got_b = 0
    rag_b = 0
    drop_ov = 0
    target_b = int(target_mb * MB)
    rag_cap = int(rag_mb * MB)
    files = sorted(RAW_S23.glob("cp_pubmed_pubmed.chunk.*.jsonl.gz"))
    for fp in files:
        if got_b >= target_b:
            break
        log(f"[MED] Scanning {fp.name} ...")
        for row in iter_gz_jsonl(fp):
            if got_b >= target_b:
                break
            raw = str(row.get("text") or "")
            if len(raw) < 600:
                continue
            doc = clean_doc(raw, max_chars=14000)
            if len(doc) < 600:
                continue
            sig = norm_key(doc[:160])
            if sig in seen:
                continue
            if has_overlap(doc, grams):
                drop_ov += 1
                continue
            seen.add(sig)
            dom.append(doc)
            got_b += len(doc.encode("utf-8", errors="ignore")) + 2
            if rag_b < rag_cap:
                sn = make_rag_snippet("Medicine/Biomed | PubMed-OA", doc)
                rag.append(sn)
                rag_b += len(sn.encode("utf-8", errors="ignore")) + 2
    log(f"[MED] PubMed-OA: docs={len(dom):,} ({got_b/MB:.1f} MB) | rag={len(rag):,} ({rag_b/MB:.1f} MB) | drop_ov={drop_ov}")
    return dom, rag, drop_ov


def mine_stackexchange_targeted(
    grams: Set[Tuple[str, ...]],
    med_dom: List[str], med_rag: List[str],
    econ_cap_mb: float = 70.0, law_cap_mb: float = 15.0,
) -> Dict[str, Any]:
    se_files = sorted(list(RAW_DIR.glob("se_*.json.gz")) + list(RAW_ADDON.glob("se_*.json.gz")))
    econ_dom: List[str] = []
    econ_rag: List[str] = []
    law_dom: List[str] = []
    law_rag: List[str] = []
    med_se_n = 0
    seen: Set[str] = set()
    econ_b = 0
    law_b = 0
    med_se_b = 0
    drop_ov = 0
    site_counts: Dict[str, int] = collections.Counter()
    econ_cap = int(econ_cap_mb * MB)
    law_cap = int(law_cap_mb * MB)
    med_se_cap = int(30 * MB)

    for fp in se_files:
        log(f"[SE] Scanning {fp.name} ...")
        for row in iter_gz_jsonl(fp):
            meta = row.get("metadata") or {}
            site = str(meta.get("site") or "").lower().strip()
            if site not in MED_SE_SITES and site not in ECON_STEM_SE_SITES and site not in LAW_SE_SITES:
                continue
            raw = str(row.get("text") or "")
            if len(raw) < 250:
                continue
            doc = clean_doc(raw, max_chars=10000)
            if len(doc) < 250:
                continue
            sig = norm_key(doc[:160])
            if sig in seen:
                continue
            if has_overlap(doc, grams):
                drop_ov += 1
                continue
            seen.add(sig)
            b_sz = len(doc.encode("utf-8", errors="ignore")) + 2
            label = site.split(".")[0].capitalize()
            if site in MED_SE_SITES and med_se_b < med_se_cap:
                med_dom.append(doc)
                if len(med_rag) < 16000:
                    med_rag.append(make_rag_snippet(f"Medicine/Biomed | SE-{label}", doc))
                med_se_b += b_sz
                med_se_n += 1
                site_counts[site] += 1
            elif site in ECON_STEM_SE_SITES and econ_b < econ_cap:
                econ_dom.append(doc)
                if len(econ_rag) < 6000:
                    econ_rag.append(make_rag_snippet(f"Econ/STEM | SE-{label}", doc))
                econ_b += b_sz
                site_counts[site] += 1
            elif site in LAW_SE_SITES and law_b < law_cap:
                law_dom.append(doc)
                if len(law_rag) < 3500:
                    law_rag.append(make_rag_snippet("US Law | SE-Law", doc))
                law_b += b_sz
                site_counts[site] += 1
    log(
        f"[SE] med={med_se_n:,} ({med_se_b/MB:.1f} MB) | econ_stem={len(econ_dom):,} ({econ_b/MB:.1f} MB) "
        f"| law={len(law_dom):,} ({law_b/MB:.1f} MB) | drop_ov={drop_ov}"
    )
    return {
        "econ_dom": econ_dom,
        "econ_rag": econ_rag,
        "law_dom": law_dom,
        "law_rag": law_rag,
        "med_se_added": med_se_n,
        "med_se_bytes": med_se_b,
        "econ_se_bytes": econ_b,
        "law_se_bytes": law_b,
        "drop_ov": drop_ov,
        "site_counts": dict(site_counts),
    }


def mine_arxiv_econ_stem(
    grams: Set[Tuple[str, ...]],
    econ_dom: List[str], econ_rag: List[str],
    target_total_mb: float = 160.0, rag_cap_mb: float = 8.0,
) -> Tuple[int, int, int]:
    cur_b = sum(len(d.encode("utf-8", errors="ignore")) + 2 for d in econ_dom)
    cur_rag_b = sum(len(r.encode("utf-8", errors="ignore")) + 2 for r in econ_rag)
    target_b = int(target_total_mb * MB)
    rag_cap = int(rag_cap_mb * MB)
    seen = {norm_key(d[:160]) for d in econ_dom}
    added = 0
    drop_ov = 0

    arx_files = sorted(list(RAW_LLM.glob("arxiv-papers-*.json.gz")) + list(RAW_DIR.glob("cp_arxiv_*.json.gz")))
    for fp in arx_files:
        if cur_b >= target_b:
            break
        log(f"[ARXIV] Scanning {fp.name} ...")
        for row in iter_gz_jsonl(fp):
            if cur_b >= target_b:
                break
            raw = str(row.get("text") or "")
            if len(raw) < 800:
                continue
            head = raw[:2000]
            hits = ECON_FIN_STEM_RE.findall(head)
            if len(hits) < 2:
                continue
            doc = clean_doc(raw, max_chars=12000)
            if len(doc) < 800:
                continue
            sig = norm_key(doc[:160])
            if sig in seen:
                continue
            if has_overlap(doc, grams):
                drop_ov += 1
                continue
            seen.add(sig)
            econ_dom.append(doc)
            cur_b += len(doc.encode("utf-8", errors="ignore")) + 2
            added += 1
            if cur_rag_b < rag_cap:
                sn = make_rag_snippet("Econ/STEM | arXiv", doc)
                econ_rag.append(sn)
                cur_rag_b += len(sn.encode("utf-8", errors="ignore")) + 2
    log(f"[ARXIV] added={added:,} | total_econ_stem={len(econ_dom):,} ({cur_b/MB:.1f} MB) | drop_ov={drop_ov}")
    return added, cur_b, drop_ov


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

    # 1. TACO-verified parquet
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

    # 2. APPS train.jsonl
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

    # 3. CodeContests parquet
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

    # Slice A: Medicine / Biomed (PubMed + SE medical/bio/health)
    med_dom, med_rag, med_drop = mine_slice_a_pubmed(grams, target_mb=150.0, rag_mb=10.0)

    # SE sweep -> Medicine SE, Econ/Finance/STEM SE, Law SE
    se_res = mine_stackexchange_targeted(grams, med_dom, med_rag, econ_cap_mb=70.0, law_cap_mb=15.0)
    econ_dom: List[str] = se_res["econ_dom"]
    econ_rag: List[str] = se_res["econ_rag"]

    # Slice B: arXiv Economics / Finance / Physics / Chemistry
    arx_added, econ_total_b, arx_drop = mine_arxiv_econ_stem(grams, econ_dom, econ_rag, target_total_mb=160.0, rag_cap_mb=8.0)

    # Write 23_medicine_biomed.txt + rag_medicine_biomed.txt
    OUT_MED_DOM.write_text("\n\n".join(med_dom) + "\n\n", encoding="utf-8")
    OUT_MED_RAG.write_text("\n\n".join(med_rag) + "\n\n", encoding="utf-8")

    # Write 24_econ_finance_stem.txt + rag_econ_finance.txt
    OUT_ECON_DOM.write_text("\n\n".join(econ_dom) + "\n\n", encoding="utf-8")
    OUT_ECON_RAG.write_text("\n\n".join(econ_rag) + "\n\n", encoding="utf-8")

    # Append/dedup Law SE into 22_us_law.txt + rag_us_law.txt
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

    # Slice C: Expand Python RLVR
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
