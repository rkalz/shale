"""Shared constants, shingle dedup, and PubMed/StackExchange/arXiv mining helpers."""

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

REPO_ROOT = Path(__file__).resolve().parents[3]
_RLVR_SCRIPTS = str(REPO_ROOT / "scripts" / "rlvr")
if _RLVR_SCRIPTS not in sys.path:
    sys.path.insert(0, _RLVR_SCRIPTS)

import verifiers as V  # noqa: E402, F401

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
