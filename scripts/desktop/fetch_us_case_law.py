#!/usr/bin/env python3
"""Fetch public-domain U.S. Supreme Court & State Supreme Court opinions for Shale.

Strictly public-domain U.S. judicial opinions (zero AI-generated text, zero eval/val leaks).
Source discovery order (polite, fail-fast on HTTP errors/anti-bot gates):
  1. HuggingFace `harvard-lil/cold-cases` (Harvard LIL Caselaw Access Project / COLD Cases)
  2. HuggingFace `pile-of-law/pile-of-law` (`courtlistener_opinions`) or `free-law/courtlistener`
  3. Free Law Project / CourtListener public search API (per-host paced)

Outputs (appends/dedups cleanly into existing US law files without removing prior cards/articles):
  - /mnt/f/shale-data/v7/domains/22_us_law.txt
  - /mnt/f/shale-data/rag_us_law.txt
  - /mnt/f/shale-data/v7/us_case_law_manifest.json
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_DIR = V7_DIR / "raw_us_case_law"
VAL_PATH = V7_DIR / "val_v7_balanced.txt"
EVALS_DIR = DATA_DIR / "evals"

OUT_DOM = DOM_DIR / "22_us_law.txt"
OUT_RAG = DATA_DIR / "rag_us_law.txt"
OUT_MANIFEST = V7_DIR / "us_case_law_manifest.json"
OUT_FED_MANIFEST = V7_DIR / "us_federal_circuits_manifest.json"
OUT_SPEC_MANIFEST = V7_DIR / "us_scotus_specialty_manifest.json"

SCOTUS_SPECIALTY_CAPS: Dict[str, int] = {
    "Supreme Court of the United States": 2000,
    "Supreme Court of Delaware": 350,
    "Court of Chancery of Delaware": 100,
    "United States Tax Court": 300,
    "District of Columbia Court of Appeals": 200,
    "United States Court of Federal Claims": 200,
    "United States Court of International Trade": 200,
}

PYDEPS = DATA_DIR / ".pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

MB = 1024 * 1024
WORD_RE = re.compile(r"[a-z0-9]+")
WS_RE = re.compile(r"[ \t\f\v]+")
UA = "ShaleOpenCorpus/1.0 (public-domain US case law; polite-fetch)"

# Strictly match U.S. Supreme Court & State Supreme Courts / Courts of Last Resort
HIGH_COURT_RE = re.compile(
    r"(?:supreme court of the united states|u\.s\. supreme court|\bscotus\b|"
    r"court of appeals of new york|new york court of appeals|"
    r"supreme judicial court|"
    r"court of criminal appeals|"
    r"\bsupreme court\b)",
    re.IGNORECASE,
)
EXCLUDE_COURT_RE = re.compile(
    r"(?:district court|bankruptcy|magistrate|municipal|probate|family court|"
    r"tax court|superior court|appellate division|court of common pleas|"
    r"chancery|county court|circuit court|justice court|traffic|housing|"
    r"supreme court of new york|n\.y\. sup\. ct\.)",  # NY "Supreme Court" is trial-level!
    re.IGNORECASE,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(text: str) -> str:
    return WS_RE.sub(" ", text.replace("\n", " ").strip().lower())


def clean_text(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return t.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(4 * MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def fetch_json(url: str, timeout: int = 20) -> Optional[Any]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as e:
        log(f"  [WARN] fetch_json failed ({url[:90]}): {e}")
        return None


def download_file(url: str, dst: Path, timeout: int = 240) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    if shutil.which("aria2c"):
        cmd = [
            "aria2c", "-x", "4", "-s", "4", "-k", "1M",
            "--continue=true", "--max-tries=2", "--retry-wait=2",
            "--timeout=45", "--connect-timeout=15",
            "--summary-interval=0", "--console-log-level=warn",
            "-d", str(dst.parent), "-o", tmp.name, url,
        ]
        try:
            rc = subprocess.run(cmd, timeout=timeout, check=False).returncode
            if rc == 0 and tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dst)
                return True
        except Exception as e:
            log(f"  [WARN] aria2c failed for {dst.name}: {e}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1 * MB)
                if not buf:
                    break
                out.write(buf)
        if tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dst)
            return True
    except Exception as e:
        log(f"  [WARN] urllib download failed for {dst.name}: {e}")
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
    return False


def build_val_eval_shingles() -> Set[Tuple[str, ...]]:
    grams: Set[Tuple[str, ...]] = set()
    files: List[Path] = []
    if VAL_PATH.exists():
        files.append(VAL_PATH)
    if EVALS_DIR.exists():
        files.extend(EVALS_DIR.rglob("*.jsonl"))
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            continue
        words = WORD_RE.findall(txt)
        for i in range(0, max(0, len(words) - 15), 4):
            grams.add(tuple(words[i : i + 16]))
    return grams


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


FED_CIRCUIT_RE = re.compile(
    r"(?:united states court of appeals|u\.s\. court of appeals|"
    r"court of appeals for the (?:first|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth|tenth|eleventh|district of columbia|federal) circuit|"
    r"circuit court of appeals)",
    re.IGNORECASE,
)
FED_EXCLUDE_RE = re.compile(
    r"(?:district court|bankruptcy|magistrate|municipal|probate|family court|"
    r"tax court|superior court|chancery|county court|justice court|traffic|housing)",
    re.IGNORECASE,
)


def is_federal_circuit(court_name: str) -> bool:
    if not court_name:
        return False
    if FED_EXCLUDE_RE.search(court_name):
        return False
    return bool(FED_CIRCUIT_RE.search(court_name))


def is_high_court(court_name: str, court_code: str = "") -> bool:
    cc = court_code.strip().lower()
    if cc in {"scotus", "us", "ny", "cal", "del", "tex", "texcrimapp", "mass", "nj", "fla", "ill", "pa", "va", "ohio", "wash", "ga", "nc", "mich", "minn", "colo", "or", "wi", "md", "ct", "az", "tn", "mo", "in", "la", "al", "ky", "sc", "ok", "okcrimapp", "ks", "ia", "ut", "nv", "nm", "id", "mt", "wy", "nd", "sd", "ne", "me", "nh", "vt", "ri", "wv", "ak", "hi", "ar", "ms"}:
        if not EXCLUDE_COURT_RE.search(court_name):
            return True
    if not court_name:
        return False
    if EXCLUDE_COURT_RE.search(court_name):
        return False
    return bool(HIGH_COURT_RE.search(court_name))


def extract_opinion_text(row: Dict[str, Any]) -> Tuple[str, str, str, str]:
    """Dynamically extract (case_name, court, year, text) from CAP/COLD/CourtListener rows."""
    case_name = str(
        row.get("case_name")
        or row.get("name_abbreviation")
        or row.get("name")
        or row.get("title")
        or ""
    ).strip()
    court = str(
        row.get("court_full_name")
        or row.get("court_name")
        or row.get("court")
        or row.get("court_short_name")
        or ""
    ).strip()
    if court.startswith("{") and ("name" in court):
        try:
            co = json.loads(court)
            court = str(co.get("name") or co.get("name_abbreviation") or court)
        except Exception:
            pass
    if isinstance(row.get("court"), dict):
        court = str(row["court"].get("name") or row["court"].get("name_abbreviation") or court)
    if not court and isinstance(row.get("jurisdiction"), str):
        court = row["jurisdiction"].strip()
    elif not court and isinstance(row.get("jurisdiction"), dict):
        court = str(row["jurisdiction"].get("name_long") or row["jurisdiction"].get("name") or "")

    date_s = str(row.get("decision_date") or row.get("date_filed") or row.get("date") or "")
    ym = re.search(r"\b(1[789]\d{2}|20\d{2})\b", date_s)
    year = ym.group(1) if ym else ""

    text = ""
    raw_op = row.get("opinions")
    if isinstance(raw_op, str) and raw_op.strip():
        if raw_op.lstrip().startswith("["):
            try:
                ops = json.loads(raw_op)
                parts = [str(o.get("opinion_text") or o.get("text") or "") for o in ops if isinstance(o, dict)]
                text = "\n".join(p for p in parts if p.strip())
            except Exception:
                text = raw_op
        else:
            text = raw_op
    elif isinstance(raw_op, list):
        parts = [str(o.get("opinion_text") or o.get("text") or "") if isinstance(o, dict) else str(o) for o in raw_op]
        text = "\n".join(p for p in parts if p.strip())
    if not text and isinstance(row.get("casebody"), dict):
        ops = row["casebody"].get("opinions") or []
        parts = [str(o.get("text") or "") for o in ops if isinstance(o, dict)]
        text = "\n".join(p for p in parts if p.strip())
    if not text and isinstance(row.get("casebody"), str):
        try:
            cb = json.loads(row["casebody"])
            if isinstance(cb, dict):
                data = cb.get("data", cb)
                ops = data.get("opinions") or []
                parts = [str(o.get("text") or "") for o in ops if isinstance(o, dict)]
                text = "\n".join(p for p in parts if p.strip())
        except Exception:
            text = row["casebody"]
    if not text:
        text = str(row.get("text") or row.get("plain_text") or row.get("opinion_text") or row.get("body") or "")

    # Strip HTML tags if present
    if "<p>" in text or "<br" in text or "<div>" in text:
        text = re.sub(r"<[^>]+>", " ", text)
    return case_name, court, year, clean_text(text)


def iter_hf_repo_parquet(repo: str, max_shards: int = 3) -> Tuple[str, List[Path]]:
    """Try datasets-server parquet endpoint then HF repo tree API."""
    downloaded: List[Path] = []
    meta = fetch_json(f"https://datasets-server.huggingface.co/parquet?dataset={urllib.parse.quote(repo)}")
    urls: List[Tuple[str, str]] = []
    if meta and isinstance(meta.get("parquet_files"), list):
        for pf in meta["parquet_files"]:
            u = pf.get("url", "")
            fn = pf.get("filename") or Path(u).name
            if u and fn.endswith(".parquet"):
                urls.append((fn, u))
    if not urls:
        tree = fetch_json(f"https://huggingface.co/api/datasets/{repo}/tree/main")
        if isinstance(tree, list):
            for entry in tree:
                p = str(entry.get("path", ""))
                if entry.get("type") == "file" and (p.endswith(".parquet") or p.endswith(".jsonl.gz") or p.endswith(".jsonl")):
                    urls.append((Path(p).name, f"https://huggingface.co/datasets/{repo}/resolve/main/{p}"))
    if not urls:
        return repo, []
    log(f"[SOURCE] {repo}: found {len(urls)} shard(s), pulling up to {max_shards}")
    for fn, u in urls[:max_shards]:
        dst = RAW_DIR / f"{repo.replace('/', '_')}_{fn}"
        if download_file(u, dst):
            downloaded.append(dst)
        else:
            log(f"  [WARN] Could not download {fn} from {repo}")
    return repo, downloaded


def iter_file_rows(path: Path) -> Iterable[Dict[str, Any]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq  # type: ignore

        pf = pq.ParquetFile(str(path))
        names = set(pf.schema_arrow.names)
        want = [c for c in names if c in {
            "case_name", "name", "name_abbreviation", "title",
            "court", "court_full_name", "court_short_name", "court_name", "jurisdiction",
            "decision_date", "date_filed", "date", "citation", "citations",
            "opinions", "casebody", "text", "plain_text", "opinion_text", "body",
        }]
        cols = want if want else None
        for batch in pf.iter_batches(batch_size=512, columns=cols):
            for row in batch.to_pylist():
                yield row
    elif path.name.endswith(".gz"):
        import gzip
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        yield json.loads(ln)
                    except Exception:
                        pass
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if ln:
                    try:
                        yield json.loads(ln)
                    except Exception:
                        pass


def fetch_courtlistener_api(target_mb: float, max_opinions: int, grams: Set[Tuple[str, ...]]) -> Tuple[List[str], List[str], Dict[str, int], int]:
    """Fallback B: Free Law Project / CourtListener public search API."""
    courts = ["scotus", "ny", "cal", "del", "tex", "mass", "nj", "fla", "ill", "pa", "va", "ohio", "wash"]
    dom_out: List[str] = []
    rag_out: List[str] = []
    court_counts: Dict[str, int] = collections.Counter()
    dropped_ov = 0
    total_b = 0
    target_b = int(target_mb * MB)
    per_court_cap = max(50, max_opinions // len(courts))

    for cc in courts:
        if total_b >= target_b or len(dom_out) >= max_opinions:
            break
        url = f"https://www.courtlistener.com/api/rest/v4/search/?type=o&court={cc}&order_by=citeCount+desc"
        data = fetch_json(url, timeout=15)
        if not data or not isinstance(data.get("results"), list):
            log(f"  [CL-API] {cc}: unavailable/gated, moving on")
            if not data:
                break
            continue
        got_c = 0
        for item in data["results"]:
            if got_c >= per_court_cap or total_b >= target_b or len(dom_out) >= max_opinions:
                break
            name = str(item.get("caseName") or item.get("case_name") or "").strip()
            court = str(item.get("court") or cc.upper()).strip()
            date_s = str(item.get("dateFiled") or item.get("date_filed") or "")
            ym = re.search(r"\b(1[789]\d{2}|20\d{2})\b", date_s)
            year = ym.group(1) if ym else ""
            txt = clean_text(str(item.get("snippet") or item.get("text") or ""))
            if not name or len(txt) < 180:
                continue
            if has_overlap(txt, grams):
                dropped_ov += 1
                continue
            hdr = f"{court} | {name} ({year})" if year else f"{court} | {name}"
            dom_blk = clean_text(f"{hdr}\n{txt[:10000]}")
            snip = WS_RE.sub(" ", txt.replace("\n", " ")).strip()[:950]
            rag_blk = f"[US Case Law | {hdr}] {snip}"
            dom_out.append(dom_blk)
            rag_out.append(rag_blk)
            total_b += len(dom_blk.encode("utf-8", errors="ignore")) + 2
            court_counts[court] += 1
            got_c += 1
        time.sleep(0.35)
    return dom_out, rag_out, dict(court_counts), dropped_ov


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch public-domain U.S. Supreme Court & State Supreme Court opinions.")
    ap.add_argument("--target-mb", type=float, default=35.0, help="Target added MB for 22_us_law.txt (default: 35)")
    ap.add_argument("--max-opinions", type=int, default=4500, help="Max opinions to add (default: 4500)")
    ap.add_argument("--per-court-cap", type=int, default=550, help="Max opinions per court for diversity (default: 550)")
    ap.add_argument("--max-shards", type=int, default=3, help="Max shards to download per HF repo (default: 3)")
    ap.add_argument("--include-federal-circuits", action="store_true", help="Include the 13 U.S. Courts of Appeals alongside high courts")
    ap.add_argument("--federal-circuits-only", action="store_true", help="Mine only the 13 U.S. Courts of Appeals (reuses cached shards)")
    ap.add_argument("--scotus-and-specialty", action="store_true", help="Mine SCOTUS deep set + DE Supreme/Chancery + Tax/Fed Claims/CIT/DC Appeals (reuses cached shards)")
    args = ap.parse_args()

    t0 = time.time()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    grams = build_val_eval_shingles()
    log(f"[CASE-LAW] Loaded {len(grams):,} val/eval 16-word shingles (step=4)")

    target_b = int(args.target_mb * MB)
    dom_new: List[str] = []
    rag_new: List[str] = []
    court_counts: Dict[str, int] = collections.Counter()
    seen_titles: Set[str] = set()
    existing_hdr_keys: Set[str] = set()
    if args.scotus_and_specialty and OUT_DOM.exists():
        for b in OUT_DOM.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            bs = b.strip()
            if bs:
                existing_hdr_keys.add(norm_key(bs.splitlines()[0])[:160])
        log(f"[CASE-LAW] Pre-loaded {len(existing_hdr_keys):,} existing 22_us_law.txt headers for fresh-only caps")
    dropped_ov = 0
    total_b = 0
    source_used = "none"

    cached_cold = sorted(RAW_DIR.glob("harvard-lil_cold-cases_*.parquet"))
    hf_candidates = [
        "harvard-lil/cold-cases",
        "free-law/courtlistener",
        "pile-of-law/pile-of-law",
    ]
    for repo in hf_candidates:
        if len(dom_new) >= 200 and total_b >= target_b:
            break
        if repo == "harvard-lil/cold-cases" and cached_cold:
            shards = cached_cold[: args.max_shards]
            log(f"[CACHE] Reusing {len(shards)} cached harvard-lil/cold-cases shard(s) (zero download)")
        else:
            _repo, shards = iter_hf_repo_parquet(repo, max_shards=args.max_shards)
        if not shards:
            continue
        source_used = repo
        log(f"[PARSE] Scanning {len(shards)} shard(s) from {repo} ...")
        for sp in shards:
            if total_b >= target_b or len(dom_new) >= args.max_opinions:
                break
            try:
                it = iter_file_rows(sp)
                inspected = 0
                for row in it:
                    inspected += 1
                    if inspected == 1:
                        log(f"  [SCHEMA] {sp.name} keys={sorted(row.keys())[:18]}")
                    if total_b >= target_b or len(dom_new) >= args.max_opinions:
                        break
                    name, court, year, text = extract_opinion_text(row)
                    if not name or not court or len(text) < 600:
                        continue
                    if args.scotus_and_specialty:
                        if court not in SCOTUS_SPECIALTY_CAPS:
                            continue
                        c_cap = SCOTUS_SPECIALTY_CAPS[court]
                    elif args.federal_circuits_only:
                        if not is_federal_circuit(court):
                            continue
                        c_cap = args.per_court_cap
                    elif args.include_federal_circuits:
                        if not (is_high_court(court) or is_federal_circuit(court)):
                            continue
                        c_cap = max(args.per_court_cap, 1200) if "united states" in court.lower() or "scotus" in court.lower() else args.per_court_cap
                    else:
                        if not is_high_court(court):
                            continue
                        c_cap = max(args.per_court_cap, 1200) if "united states" in court.lower() or "scotus" in court.lower() else args.per_court_cap
                    if court_counts[court] >= c_cap:
                        continue
                    tkey = norm_key(f"{court}|{name}|{year}")[:160]
                    if tkey in seen_titles:
                        continue
                    hdr = f"{court} | {name} ({year})" if year else f"{court} | {name}"
                    if args.scotus_and_specialty and norm_key(hdr)[:160] in existing_hdr_keys:
                        continue
                    # Keep focused opening/holding section (<=10,000 chars)
                    excerpt = text[:10000].strip()
                    if len(excerpt) == 10000:
                        cut = excerpt.rfind(". ", 6000, 10000)
                        if cut > 6000:
                            excerpt = excerpt[: cut + 1]
                    if has_overlap(excerpt, grams):
                        dropped_ov += 1
                        continue
                    seen_titles.add(tkey)
                    hdr = f"{court} | {name} ({year})" if year else f"{court} | {name}"
                    dom_blk = clean_text(f"{hdr}\n{excerpt}")
                    snip = WS_RE.sub(" ", excerpt.replace("\n", " ")).strip()
                    if len(snip) > 950:
                        cut = snip.rfind(". ", 450, 950)
                        snip = snip[: cut + 1] if cut >= 450 else snip[:950]
                    rag_blk = f"[US Case Law | {hdr}] {snip}"
                    dom_new.append(dom_blk)
                    rag_new.append(rag_blk)
                    court_counts[court] += 1
                    total_b += len(dom_blk.encode("utf-8", errors="ignore")) + 2
                    if len(dom_new) % 500 == 0:
                        log(f"  [CASE-LAW] +{len(dom_new):,} opinions | {total_b/MB:.1f}/{args.target_mb:.1f} MB | courts={len(court_counts)} | drop_ov={dropped_ov}")
            except Exception as e:
                log(f"  [WARN] Error reading {sp.name}: {e}")
        if len(dom_new) >= 200:
            break

    # Fallback B: CourtListener API if HF yielded < 200 opinions
    if len(dom_new) < 200:
        log("[CASE-LAW] HF sources yielded <200 opinions; trying CourtListener public API fallback...")
        cl_dom, cl_rag, cl_cc, cl_drop = fetch_courtlistener_api(args.target_mb, args.max_opinions, grams)
        if cl_dom:
            source_used = "courtlistener_api" if not dom_new else f"{source_used}+courtlistener_api"
            dom_new.extend(cl_dom)
            rag_new.extend(cl_rag)
            for k, v in cl_cc.items():
                court_counts[k] += v
            dropped_ov += cl_drop
            total_b = sum(len(b.encode("utf-8", errors="ignore")) + 2 for b in dom_new)

    if len(dom_new) == 0:
        log("[CASE-LAW] ERROR: 0 opinions retrieved from all sources!")
        return 2

    # Merge/dedup cleanly into existing 22_us_law.txt & rag_us_law.txt
    existing_dom = [b.strip() for b in OUT_DOM.read_text(encoding="utf-8", errors="ignore").split("\n\n") if b.strip()] if OUT_DOM.exists() else []
    existing_rag = [b.strip() for b in OUT_RAG.read_text(encoding="utf-8", errors="ignore").split("\n\n") if b.strip()] if OUT_RAG.exists() else []
    seen_dom = {norm_key(b.splitlines()[0])[:160] for b in existing_dom if b.splitlines()}
    seen_rag = {norm_key(b[:160]) for b in existing_rag}

    added_dom = 0
    added_rag = 0
    for d_blk, r_blk in zip(dom_new, rag_new):
        dk = norm_key(d_blk.splitlines()[0])[:160]
        rk = norm_key(r_blk[:160])
        if dk not in seen_dom:
            existing_dom.append(d_blk)
            seen_dom.add(dk)
            added_dom += 1
        if rk not in seen_rag:
            existing_rag.append(r_blk)
            seen_rag.add(rk)
            added_rag += 1

    OUT_DOM.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOM.write_text("\n\n".join(existing_dom) + "\n\n", encoding="utf-8")
    OUT_RAG.write_text("\n\n".join(existing_rag) + "\n\n", encoding="utf-8")

    top_courts = dict(sorted(court_counts.items(), key=lambda kv: -kv[1])[:25])
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "strictly public-domain U.S. judicial opinions; zero AI text; zero val/eval leaks",
        "source": source_used,
        "opinions_fetched": len(dom_new),
        "added_dom": added_dom,
        "added_rag": added_rag,
        "dropped_overlaps": dropped_ov,
        "unique_courts": len(court_counts),
        "top_courts": top_courts,
        "domain_file": str(OUT_DOM),
        "domain_blocks": len(existing_dom),
        "domain_bytes": OUT_DOM.stat().st_size,
        "domain_sha256": sha256_file(OUT_DOM),
        "rag_file": str(OUT_RAG),
        "rag_passages": len(existing_rag),
        "rag_bytes": OUT_RAG.stat().st_size,
        "rag_sha256": sha256_file(OUT_RAG),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    manifest_out = (
        OUT_SPEC_MANIFEST if args.scotus_and_specialty
        else (OUT_FED_MANIFEST if args.federal_circuits_only else OUT_MANIFEST)
    )
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(
        f"[CASE-LAW DONE] source={source_used} added_dom={added_dom:,} added_rag={added_rag:,} "
        f"drop_ov={dropped_ov} courts={len(court_counts)} | "
        f"22_us_law.txt={OUT_DOM.stat().st_size/MB:.2f} MB ({len(existing_dom):,} blocks) | "
        f"rag_us_law.txt={OUT_RAG.stat().st_size/MB:.2f} MB ({len(existing_rag):,} passages) in {manifest['elapsed_sec']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
