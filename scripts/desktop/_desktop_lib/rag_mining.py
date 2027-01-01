"""Shared constants, passage cleaning, parallel domain mining, and pack writers for RAG builds."""

from __future__ import annotations

import concurrent.futures
import hashlib
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_PYDEPS = Path("/mnt/f/shale-data/.pydeps")
if _PYDEPS.is_dir() and str(_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_PYDEPS))

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_ADDON = V7_DIR / "raw_addon"
RAW_S23 = V7_DIR / "raw_stage2_3"
MANIFEST_PATH = DATA_DIR / "rag_manifest.json"
OPEN_RAG_NAME = "rag_open_v7.silrag"
OPEN_RAG_ATTRIBUTION = DATA_DIR / "rag_open_v7_ATTRIBUTION.md"

# Strictly local-only packs (never included in redistributable rag_open_v7.silrag)
LOCAL_ONLY_PACKS: Set[str] = {
    "rag_frontier_blogs_local.txt",
    "rag_local_custom.txt",
}

# Source-code packs separated from general knowledge indices into rag_shale_code_v7.silrag
CODE_ONLY_PACKS: Set[str] = {
    "rag_shale_codebase.txt",
}

PACK_LICENSES: Dict[str, Tuple[str, str]] = {
    "rag_wiki_2026.txt": ("CC-BY-SA 4.0", "Wikipedia 2026 encyclopedia excerpts"),
    "rag_wiktionary_idioms.txt": ("CC-BY-SA 4.0", "English Wiktionary idioms, proverbs, phrases, and concise definitions (via Kaikki/wiktextract)"),
    "rag_cli_dev.txt": ("Permissive OSS / PSF / Linux man-pages", "CLI cheatsheets, Python stdlib/PEPs, Linux man pages"),
    "rag_reference_almanac.txt": ("Public Domain / CC0 1.0 / MIT", "NIST constants, SI units, periodic table, math/electronics/almanac cards"),
    "rag_everyday_extended.txt": ("CC-BY-SA 4.0 / CC-BY 3.0 / Public Domain", "Foodista, StackExchange practical Q&A, OER health/home"),
    "rag_code_se.txt": ("CC-BY-SA 4.0", "StackExchange programming Q&A digests"),
    "rag_stem_oer.txt": ("CC-BY 4.0", "OpenStax / OER STEM reference summaries"),
    "rag_howto.txt": ("CC-BY-SA 4.0 / Public Domain", "Procedural step-by-step how-to reference"),
    "rag_shale_docs.txt": ("MIT", "Shale project Markdown documentation"),
    "rag_shale_codebase.txt": ("MIT", "Shale project source code"),
    "rag_llm_research.txt": ("MIT / CC0 1.0", "Shale architecture cards + arXiv API metadata/abstracts"),
    "rag_astronomy.txt": ("Public Domain / CC0 1.0 / CC-BY 4.0", "NASA NSSDC/Exoplanet Archive, OpenStax Astronomy, arXiv astro-ph abstracts"),
    "rag_ancient_linguistics.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "Curated dossiers, Project Gutenberg, Wikipedia, arXiv abstracts"),
    "rag_systems_hw_fpga.txt": ("MIT / BSD / Apache-2.0 / CC0 1.0 / CC-BY-SA 4.0", "Permissive OSS/RTL cards, Wikipedia, arXiv cs.AR/cs.OS abstracts"),
    "rag_cpu_isa.txt": ("MIT / CC0 1.0 / CC-BY-SA 4.0", "ABI/ISA cards, Wikipedia, arXiv cs.PL/cs.AR/cs.OS abstracts"),
    "rag_crypto_math.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "NIST FIPS/curve cards, Wikipedia, arXiv cs.CR/math.NT abstracts"),
    "rag_ietf_rfcs.txt": ("IETF Trust Legal Provisions / CC0 1.0 / CC-BY-SA 4.0", "Verbatim unmodified IETF RFCs + networking cards, Wikipedia, arXiv abstracts"),
    "rag_ethics_philosophy.txt": ("MIT / CC0 1.0 / CC-BY-SA 4.0", "Philosophy/logic cards, Wikipedia, arXiv math.LO/cs.CY abstracts"),
    "rag_literature_poetry.txt": ("Public Domain / MIT / CC-BY-SA 4.0", "Literary device/meter cards & Wikipedia"),
    "rag_us_law.txt": ("Public Domain", "U.S. Government works (Constitution, federal statutes, SCOTUS & circuit opinions)"),
    "rag_medicine_biomed.txt": ("Public Domain / CC-BY 4.0 / CC-BY-SA 4.0", "NIH/MedlinePlus/PubMed OA/OpenStax (informational only)"),
    "rag_econ_finance.txt": ("Public Domain / CC0 1.0 / CC-BY 4.0 / CC-BY-SA 4.0", "OpenStax Economics, Fed/CBO fiscal & monetary policy refs, FRED/SEC educational refs, arXiv abstracts (CC0) & Wikipedia"),
    "rag_sports.txt": ("Public Domain / CC-BY-SA 4.0", "Curated rules/history cards & Wikipedia"),
    "rag_weather_meteorology.txt": ("Public Domain / CC-BY-SA 4.0", "NOAA/NWS meteorology refs, curated cards & Wikipedia"),
    "rag_world_religions.txt": ("Public Domain / CC-BY-SA 4.0", "Neutral comparative theology cards & Wikipedia"),
    "rag_retro_sdks.txt": ("MIT / CC0 1.0 / CC-BY-SA 4.0", "Original legacy PC/Mac/console/handheld API, open homebrew SDK, period-native & cross-buildchain, and emulator/GDB reference cards + Wikipedia"),
    "rag_zoning_construction.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "U.S. zoning & construction cards (all 39 cities >500K), Strong Towns (CC-BY-SA 4.0), HUD PD&R (PD), arXiv abstracts (CC0) & Wikipedia"),
    "rag_urban_crime_homelessness.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "Federal/state/city crime, homelessness, judicial policy & recidivism cards, BJS/USSC/HUD PD refs, arXiv abstracts (CC0) & Wikipedia"),
}

MB = 1024 * 1024

GEO_STUB_RE = re.compile(
    r"\b(is a commune in|is a municipality in|is a village in|is a town in|is a census-designated place in|"
    r"is an unincorporated community in|is a hamlet in|is a civil parish in|is a barangay in|"
    r"is a district in the|is a populated place in|is a ghost town in)\b",
    re.IGNORECASE,
)
WS_RE = re.compile(r"[ \t]+")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(1 * MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def clean_passage(text: str, max_chars: int = 950) -> str:
    t = text.replace("\r", "").replace("\n\n", "\n").strip()
    t = re.sub(r"\n{2,}", "\n", t)
    t = WS_RE.sub(" ", t).strip()
    if len(t) > max_chars:
        cut = t.rfind(". ", 0, max_chars)
        t = t[: cut + 1] if cut >= max_chars // 2 else t[:max_chars]
    return t.strip()


def write_pack(path: Path, passages: List[str]) -> Dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = []
    seen: Set[int] = set()
    for p in passages:
        cp = clean_passage(p, max_chars=1100)
        if len(cp) < 35:
            continue
        h = hash(cp[:160].lower())
        if h in seen:
            continue
        seen.add(h)
        cleaned.append(cp)
    body = "\n\n".join(cleaned) + ("\n\n" if cleaned else "")
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)
    info = {
        "file": path.name,
        "passages": len(cleaned),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    log(f"[PACK] {path.name}: {len(cleaned):,} passages | {info['bytes']/MB:.2f} MB")
    return info


def _split_file_ranges(path: Path, n_chunks: int) -> List[Tuple[int, int]]:
    """Split file into n_chunks byte ranges aligned strictly to \\n\\n boundaries."""
    sz = path.stat().st_size
    if sz <= 0:
        return []
    n_chunks = max(1, n_chunks)
    if n_chunks == 1:
        return [(0, sz)]
    step = sz // n_chunks
    cuts: List[int] = [0]
    with path.open("rb") as f:
        for i in range(1, n_chunks):
            pos = i * step
            if pos <= cuts[-1]:
                continue
            f.seek(pos)
            tail = b""
            found = -1
            cur = pos
            while cur < sz and (cur - pos) < 4 * MB:
                buf = f.read(min(64 * 1024, sz - cur))
                if not buf:
                    break
                blob = tail + buf
                base = cur - len(tail)
                idx_lf = blob.find(b"\n\n")
                idx_crlf = blob.find(b"\r\n\r\n")
                if idx_lf >= 0 and (idx_crlf < 0 or idx_lf < idx_crlf):
                    found = base + idx_lf + 2
                    break
                if idx_crlf >= 0:
                    found = base + idx_crlf + 4
                    break
                tail = blob[-4:]
                cur += len(buf)
            if found > cuts[-1] and found < sz:
                cuts.append(found)
    cuts.append(sz)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


_MINE_CTX: Dict[str, object] = {}


def _mine_domain_range(rng_pair: Tuple[int, int]) -> List[Tuple[int, str]]:
    start, end = rng_pair
    path = _MINE_CTX["path"]
    tag = str(_MINE_CTX["tag"])
    filter_re = _MINE_CTX["filter_re"]
    skip_re = _MINE_CTX["skip_re"]
    max_chars = int(_MINE_CTX["max_chars"])  # type: ignore[arg-type]
    stride_skip = int(_MINE_CTX["stride_skip"])  # type: ignore[arg-type]
    assert isinstance(path, Path)

    with path.open("rb") as f:
        f.seek(start)
        raw = f.read(end - start).decode("utf-8", errors="ignore")

    items: List[Tuple[int, str]] = []
    seen_local: Set[int] = set()
    idx = 0
    for part in re.split(r"\r?\n\r?\n", raw):
        blk = part.strip()
        if not blk:
            continue
        idx += 1
        if stride_skip and (idx % (stride_skip + 1)) != 0:
            continue
        if len(blk) < 120:
            continue
        if skip_re and skip_re.search(blk[:400]):  # type: ignore[union-attr]
            continue
        if filter_re and not filter_re.search(blk[:600]):  # type: ignore[union-attr]
            continue
        lead = clean_passage(blk, max_chars=max_chars)
        h = hash(lead[:120].lower())
        if h in seen_local:
            continue
        seen_local.add(h)
        items.append((h, f"[{tag}] {lead}"))
    return items


def mine_text_domain(path: Path, tag: str, target_bytes: int, filter_re: Optional[re.Pattern[str]] = None,
                     skip_re: Optional[re.Pattern[str]] = None, max_chars: int = 700,
                     stride_skip: int = 0) -> List[str]:
    if not path.exists() or target_bytes <= 0:
        return []
    out: List[str] = []
    got = 0
    seen: Set[int] = set()

    fsize = path.stat().st_size
    n_workers = min(8, os.cpu_count() or 4)
    use_fork = fsize >= 32 * MB and n_workers > 1 and ("fork" in multiprocessing.get_all_start_methods())
    if use_fork:
        ranges = _split_file_ranges(path, n_workers * 2)
        global _MINE_CTX
        _MINE_CTX = {
            "path": path,
            "tag": tag,
            "filter_re": filter_re,
            "skip_re": skip_re,
            "max_chars": max_chars,
            "stride_skip": stride_skip,
        }
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("fork"),
            ) as ex:
                results = list(ex.map(_mine_domain_range, ranges))
        finally:
            _MINE_CTX = {}
        for chunk_items in results:
            if got >= target_bytes:
                break
            for h, rec in chunk_items:
                if h in seen:
                    continue
                seen.add(h)
                out.append(rec)
                got += len(rec.encode("utf-8", errors="ignore")) + 2
                if got >= target_bytes:
                    break
        return out

    cur: List[str] = []
    idx = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line == "\n" and cur:
                blk = "".join(cur).strip()
                cur = []
                idx += 1
                if stride_skip and (idx % (stride_skip + 1)) != 0:
                    continue
                if len(blk) < 120:
                    continue
                if skip_re and skip_re.search(blk[:400]):
                    continue
                if filter_re and not filter_re.search(blk[:600]):
                    continue
                lead = clean_passage(blk, max_chars=max_chars)
                h = hash(lead[:120].lower())
                if h in seen:
                    continue
                seen.add(h)
                rec = f"[{tag}] {lead}"
                out.append(rec)
                got += len(rec.encode("utf-8", errors="ignore")) + 2
                if got >= target_bytes:
                    break
            else:
                cur.append(line)
    return out


def build_rag_everyday_extended() -> Dict[str, object]:
    out_p = DATA_DIR / "rag_everyday_extended.txt"
    passages: List[str] = []

    # 1. Practical DIY / Cooking / Repair / Gardening / Pets / Finance / Electronics SE
    se_re = re.compile(
        r"\b(recipe|bake|simmer|oven|substitute|woodworking|drywall|circuit breaker|plumbing|"
        r"bicycle|derailleur|chain|brake pad|spark plug|oil change|coolant|tire|soil|compost|"
        r"pruning|dog|cat|veterinar|camping|knot|tent|mortgage|compound interest|amortiz|"
        r"resistor|capacitor|mosfet|op-amp|arduino|raspberry pi|esp32|gpio|i2c|spi|uart|soldering)\b",
        re.IGNORECASE,
    )
    passages.extend(mine_text_domain(DOM_DIR / "03_stackexchange.txt", "SE-Practical", int(1.3 * MB), filter_re=se_re, max_chars=650))

    # 2. Foodista / everyday how-to / travel
    food_re = re.compile(r"\b(ingredients|preheat|tablespoon|teaspoon|cups?|minutes|bake|saute|simmer|how to|step 1|tip:|travel|transit|airport|visa)\b", re.IGNORECASE)
    passages.extend(mine_text_domain(DOM_DIR / "09_everyday_howto.txt", "Everyday-HowTo", int(1.2 * MB), filter_re=food_re, max_chars=650, stride_skip=2))

    # 3. Health / Biology / Anatomy / OER science summaries
    bio_re = re.compile(r"\b(cell|dna|rna|protein|enzyme|artery|vein|muscle|bone|neuron|hormone|vitamin|vaccine|infection|blood pressure|glucose|metabolism|ecosystem|photosynthesis|immune)\b", re.IGNORECASE)
    passages.extend(mine_text_domain(DOM_DIR / "05_textbooks_oer.txt", "OER-BioHealth", int(0.8 * MB), filter_re=bio_re, max_chars=650, stride_skip=3))
    passages.extend(mine_text_domain(DOM_DIR / "11_commonsense_science_howto.txt", "PubMed-OER", int(0.6 * MB), filter_re=bio_re, max_chars=650, stride_skip=5))

    return write_pack(out_p, passages)
