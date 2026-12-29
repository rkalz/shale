"""Wikipedia Vital Articles + enwiki26 + Simple English Wikipedia lead-paragraph pack builder."""

from __future__ import annotations

import concurrent.futures
import heapq
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from _desktop_lib.rag_mining import DATA_DIR, GEO_STUB_RE, RAW_ADDON, V7_DIR, WS_RE, log, write_pack

_WIKI_SKIP_PREFIXES = (
    "list of ", "index of ", "outline of ", "timeline of ",
    "category:", "template:", "wikipedia:", "portal:", "file:", "help:",
)
_SKIP_SECTION_EXACT = frozenset({
    "abstract", "references", "external links", "see also", "notes",
    "further reading", "bibliography", "sources", "footnotes", "gallery",
    "filmography", "discography", "track listing", "charts", "certifications",
    "personnel", "cast", "credits", "awards", "honors", "honours",
    "selected works", "selected publications", "citations", "works cited",
    "explanatory notes", "literature", "trivia", "links", "navigation",
})
_DISAMBIG_RE = re.compile(r"\b(may refer to|can refer to|commonly refers to):\s*$", re.IGNORECASE)
_EMPTY_PAREN_RE = re.compile(r"\(\s*[,;]?\s*\)")


def _clean_wiki_prose(text: str) -> str:
    s = (text or "").replace("\r", "").replace("<|endoftext|>", "").strip()
    s = WS_RE.sub(" ", _EMPTY_PAREN_RE.sub("", s)).strip()
    return s.replace(" ,", ",").replace(" .", ".")


def _clip_at_sentence(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind(". ", 0, max_chars)
    return (text[: cut + 1] if cut >= max_chars // 2 else text[:max_chars]).strip()


def _clean_wiki_lead(title: str, raw_text: str, max_chars: int = 1050) -> Optional[str]:
    t = (title or "").strip().replace("<|endoftext|>", "")
    if not t or len(t) < 2:
        return None
    tl = t.lower()
    if tl.startswith(_WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
        return None
    txt = (raw_text or "").replace("\r", "").replace("<|endoftext|>", "").strip()
    if not txt:
        return None
    m_sec = re.search(r"\n==+", txt)
    if m_sec:
        txt = txt[: m_sec.start()].strip()
    paras = [p.strip() for p in re.split(r"\n{2,}", txt) if p.strip()]
    if not paras:
        return None
    lead = _clean_wiki_prose(" ".join(paras[:3]))
    if len(lead) < 90:
        return None
    if GEO_STUB_RE.search(lead[:320]) or _DISAMBIG_RE.search(lead[:240]):
        return None
    if "may refer to:" in lead[:260].lower() or "can refer to:" in lead[:260].lower():
        return None
    hdr = f"[Wiki | {t}] "
    body_cap = max(160, max_chars - len(hdr))
    lead = _clip_at_sentence(lead, body_cap)
    return f"{hdr}{lead}"


def _wiki_api_json(params: Dict[str, str], timeout: int = 20) -> Optional[Dict[str, object]]:
    qs = urllib.parse.urlencode({**params, "format": "json"})
    url = f"https://en.wikipedia.org/w/api.php?{qs}"
    for attempt in range(3):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ShaleRAGBuilder/1.0 (https://github.com/rkalz/shale; educational offline RAG)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return None


def _fetch_wiki_vital_leads(cache_path: Path) -> List[Tuple[str, str]]:
    """Tier 1: Official English Wikipedia CC-BY-SA Vital Articles + Core Tech/CS/Science leads."""
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        out: List[Tuple[str, str]] = []
        with cache_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    ti, tx = str(row.get("title", "")).strip(), str(row.get("extract", "")).strip()
                    if ti and tx:
                        out.append((ti, tx))
                except Exception:
                    continue
        if out:
            log(f"  [WIKI-T1] Loaded {len(out):,} cached vital leads from {cache_path.name}")
            return out

    vital_pages = [
        "Wikipedia:Vital articles/Level 3",
        "Wikipedia:Vital articles/Level 4/Technology",
        "Wikipedia:Vital articles/Level 4/Physical sciences",
        "Wikipedia:Vital articles/Level 4/Biology and health sciences",
        "Wikipedia:Vital articles/Level 4/Everyday life",
        "Wikipedia:Vital articles/Level 4/Arts",
        "Wikipedia:Vital articles/Level 4/Geography",
        "Wikipedia:Vital articles/Level 4/Mathematics",
        "Wikipedia:Vital articles/Level 4/History",
        "Wikipedia:Vital articles/Level 4/People",
        "Wikipedia:Vital articles/Level 4/Philosophy and religion",
        "Wikipedia:Vital articles/Level 4/Society and social sciences",
    ]
    titles_set: Set[str] = set()
    for page in vital_pages:
        plcont: Optional[str] = None
        while True:
            params: Dict[str, str] = {
                "action": "query",
                "titles": page,
                "prop": "links",
                "plnamespace": "0",
                "pllimit": "500",
            }
            if plcont:
                params["plcontinue"] = plcont
            data = _wiki_api_json(params, timeout=20)
            if not data:
                break
            pages = (data.get("query") or {}).get("pages") or {}  # type: ignore[union-attr]
            for pg in pages.values():  # type: ignore[union-attr]
                for lk in pg.get("links") or []:
                    ti = str(lk.get("title") or "").strip()
                    if ti and not ti.lower().startswith(_WIKI_SKIP_PREFIXES):
                        titles_set.add(ti)
            cont = data.get("continue") or {}
            plcont = cont.get("plcontinue") if isinstance(cont, dict) else None
            if not plcont:
                break

    titles = sorted(titles_set)
    log(f"  [WIKI-T1] Discovered {len(titles):,} candidate Vital Articles titles via MediaWiki API")
    if not titles:
        return []

    batches = [titles[i : i + 20] for i in range(0, len(titles), 20)]

    def _fetch_batch(bt: List[str]) -> List[Tuple[str, str]]:
        params = {
            "action": "query",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exlimit": "max",
            "redirects": "1",
            "titles": "|".join(bt),
        }
        data = _wiki_api_json(params, timeout=25)
        if not data:
            return []
        pages = (data.get("query") or {}).get("pages") or {}  # type: ignore[union-attr]
        res: List[Tuple[str, str]] = []
        for pg in pages.values():  # type: ignore[union-attr]
            if not isinstance(pg, dict) or "missing" in pg:
                continue
            ti = str(pg.get("title") or "").strip()
            ex = str(pg.get("extract") or "").strip()
            if ti and ex:
                res.append((ti, ex))
        return res

    results: List[Tuple[str, str]] = []
    seen_t: Set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for idx_b, chunk in enumerate(ex.map(_fetch_batch, batches)):
            for ti, ext in chunk:
                tl = ti.lower()
                if tl not in seen_t:
                    seen_t.add(tl)
                    results.append((ti, ext))
            if (idx_b + 1) % 50 == 0:
                log(f"  [WIKI-T1] Fetched {idx_b + 1}/{len(batches)} batches ({len(results):,} leads)")

    if results:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for ti, ext in results:
                f.write(json.dumps({"title": ti, "extract": ext}, ensure_ascii=False) + "\n")
        tmp.replace(cache_path)
        log(f"  [WIKI-T1] Cached {len(results):,} vital leads -> {cache_path.name}")
    return results


def _extract_enwiki_lead_text(ab: object, sc_raw: object) -> str:
    if isinstance(ab, str) and len(ab.strip()) >= 90:
        return ab.strip()
    if not sc_raw:
        return str(ab or "").strip()
    try:
        secs = json.loads(sc_raw) if isinstance(sc_raw, str) else sc_raw
    except Exception:
        return str(ab or "").strip()
    paras: List[str] = []

    def _walk(node: object) -> None:
        if len(paras) >= 2:
            return
        if isinstance(node, dict):
            if node.get("type") == "paragraph" and isinstance(node.get("value"), str):
                val = node["value"].strip()
                if len(val) >= 40:
                    paras.append(val)
                return
            for v in node.values():
                if isinstance(v, (dict, list)):
                    _walk(v)
                    if len(paras) >= 2:
                        return
        elif isinstance(node, list):
            for item in node:
                _walk(item)
                if len(paras) >= 2:
                    return

    _walk(secs)
    return "\n\n".join(paras) if paras else str(ab or "").strip()


def _collect_section_paragraphs(node: object, out: List[str]) -> None:
    if isinstance(node, dict):
        if node.get("type") == "paragraph" and isinstance(node.get("value"), str):
            val = node["value"].strip()
            if val:
                out.append(val)
            return
        for key in ("has_parts", "sections"):
            sub = node.get(key)
            if isinstance(sub, (dict, list)):
                _collect_section_paragraphs(sub, out)
    elif isinstance(node, list):
        for item in node:
            _collect_section_paragraphs(item, out)


def _extract_key_sections(
    title: str,
    sc_raw: object,
    max_secs: int = 3,
    max_chars: int = 768,
) -> Tuple[List[str], int]:
    """Extract clean opening passages from up to max_secs non-boilerplate sections."""
    t = (title or "").strip().replace("<|endoftext|>", "")
    if not t or not sc_raw:
        return [], 0
    try:
        secs = json.loads(sc_raw) if isinstance(sc_raw, str) else sc_raw
    except Exception:
        return [], 0
    if not isinstance(secs, list):
        return [], 0

    out: List[str] = []
    total_prose_len = 0
    for sec in secs:
        if not isinstance(sec, dict):
            continue
        sec_name = _clean_wiki_prose(str(sec.get("name") or ""))
        sn_low = sec_name.lower()
        if not sec_name or sn_low in _SKIP_SECTION_EXACT or sn_low.startswith("list of "):
            continue
        if sn_low.startswith("references") or sn_low.startswith("external links"):
            continue
        paras: List[str] = []
        _collect_section_paragraphs(sec.get("has_parts") or [], paras)
        if not paras:
            continue
        for p in paras:
            total_prose_len += len(p)
        if len(out) >= max_secs:
            continue
        picked = [p for p in paras if len(p) >= 80][:2]
        if not picked:
            continue
        body = _clean_wiki_prose(" ".join(picked))
        if len(body) < 80:
            continue
        hdr = f"[Wiki | {t} — {sec_name}] "
        if len(hdr) > 158:
            trim = max(8, 158 - len(f"[Wiki | {t} — ] "))
            hdr = f"[Wiki | {t} — {sec_name[:trim].rstrip()}] "
        body_cap = max_chars - len(hdr)
        if body_cap < 80:
            continue
        body = _clip_at_sentence(body, body_cap)
        if len(hdr) + len(body) >= 80:
            out.append(f"{hdr}{body}")
    return out, total_prose_len


def build_rag_wiki_2026_v2(
    wiki_mb: float = 0.0,
    t2_cap: int = 280_000,
    t3_cap: int = 100_000,
    lead_max_chars: int = 768,
    sec_article_cap: int = 50_000,
    max_secs_per_article: int = 3,
) -> Dict[str, object]:
    """Build clean Wikipedia lead + key-section pack formatted as `[Wiki | <Title>]` / `[Wiki | <Title> — <Section>]`."""
    import pyarrow.parquet as pq  # type: ignore

    _ = wiki_mb  # retained for CLI compatibility
    out_p = DATA_DIR / "rag_wiki_2026.txt"
    seen_titles: Set[str] = set()
    passages: List[str] = []

    t1_cache = RAW_ADDON / "enwiki_vital_leads.jsonl"
    t1_rows = _fetch_wiki_vital_leads(t1_cache)
    t1_kept = 0
    for ti, ex in t1_rows:
        tl = ti.lower()
        if tl in seen_titles:
            continue
        rec = _clean_wiki_lead(ti, ex, max_chars=lead_max_chars)
        if rec:
            seen_titles.add(tl)
            passages.append(rec)
            t1_kept += 1
    log(f"  [WIKI] Tier 1 kept: {t1_kept:,} vital English Wikipedia leads")

    t1_titles: Set[str] = set(seen_titles)
    t1_sec_passages: List[str] = []
    sec_t1_seen: Set[str] = set()
    sec_heap: List[Tuple[int, str, List[str]]] = []
    sec_seen: Set[str] = set()

    t2_heap: List[Tuple[int, str, str]] = []
    t2_seen: Set[str] = set()
    en_shards = sorted((V7_DIR / "raw").glob("enwiki26_*.parquet"))
    for sp in en_shards:
        try:
            pf = pq.ParquetFile(str(sp))
            avail = set(pf.schema_arrow.names)
            title_col = "name" if "name" in avail else ("title" if "title" in avail else "")
            if not title_col:
                continue
            cols = [title_col]
            if "abstract" in avail:
                cols.append("abstract")
            if "sections" in avail:
                cols.append("sections")
            if "number_of_characters" in avail:
                cols.append("number_of_characters")
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                names = tbl.column(title_col).to_pylist()
                abs_l = tbl.column("abstract").to_pylist() if "abstract" in cols else [""] * len(names)
                sec_l = tbl.column("sections").to_pylist() if "sections" in cols else [None] * len(names)
                nc_l = tbl.column("number_of_characters").to_pylist() if "number_of_characters" in cols else [0] * len(names)
                for nm, ab, sc, nc in zip(names, abs_l, sec_l, nc_l):
                    ti = str(nm or "").strip()
                    if not ti:
                        continue
                    tl = ti.lower()
                    if tl.startswith(_WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                        continue
                    is_t1 = tl in t1_titles
                    if not is_t1 and tl not in t2_seen:
                        score = int(nc) if isinstance(nc, (int, float)) and nc > 0 else 0
                        if not (len(t2_heap) >= t2_cap and score > 0 and score <= t2_heap[0][0]):
                            lead_raw = _extract_enwiki_lead_text(ab, sc)
                            if score <= 0:
                                score = len(lead_raw)
                            if not (len(t2_heap) >= t2_cap and score <= t2_heap[0][0]):
                                rec = _clean_wiki_lead(ti, lead_raw, max_chars=lead_max_chars)
                                if rec:
                                    t2_seen.add(tl)
                                    if len(t2_heap) < t2_cap:
                                        heapq.heappush(t2_heap, (score, tl, rec))
                                    else:
                                        heapq.heapreplace(t2_heap, (score, tl, rec))
                    if sc and sec_article_cap > 0 and max_secs_per_article > 0:
                        if is_t1:
                            if tl not in sec_t1_seen:
                                sec_p, _ = _extract_key_sections(
                                    ti, sc, max_secs=max_secs_per_article, max_chars=lead_max_chars
                                )
                                if sec_p:
                                    sec_t1_seen.add(tl)
                                    t1_sec_passages.extend(sec_p)
                        elif tl not in sec_seen:
                            if len(sec_heap) >= sec_article_cap and isinstance(sc, str) and len(sc) <= sec_heap[0][0]:
                                continue
                            sec_p, prose_len = _extract_key_sections(
                                ti, sc, max_secs=max_secs_per_article, max_chars=lead_max_chars
                            )
                            if sec_p and prose_len > 0:
                                if len(sec_heap) < sec_article_cap:
                                    sec_seen.add(tl)
                                    heapq.heappush(sec_heap, (prose_len, tl, sec_p))
                                elif prose_len > sec_heap[0][0]:
                                    sec_seen.add(tl)
                                    heapq.heapreplace(sec_heap, (prose_len, tl, sec_p))
        except Exception as e:
            log(f"  [WIKI-T2] Skipping {sp.name}: {e}")
    t2_heap.sort(key=lambda x: -x[0])
    for _, tl, rec in t2_heap:
        if tl not in seen_titles:
            seen_titles.add(tl)
            passages.append(rec)
    log(f"  [WIKI] Tier 2 kept: {len(t2_heap):,} enwiki26 leads")

    t3_heap: List[Tuple[int, str, str]] = []
    t3_seen: Set[str] = set()
    ws_path = RAW_ADDON / "wiki_simple.parquet"
    if ws_path.exists():
        pf = pq.ParquetFile(str(ws_path))
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["title", "text"])
            titles = tbl.column("title").to_pylist()
            texts = tbl.column("text").to_pylist()
            for ti_raw, tx_raw in zip(titles, texts):
                ti = str(ti_raw or "").strip()
                tx = str(tx_raw or "").strip()
                if not ti or not tx:
                    continue
                tl = ti.lower()
                if tl in seen_titles or tl in t3_seen:
                    continue
                if tl.startswith(_WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                    continue
                score = len(tx)
                if len(t3_heap) >= t3_cap and score <= t3_heap[0][0]:
                    continue
                rec = _clean_wiki_lead(ti, tx, max_chars=lead_max_chars)
                if not rec:
                    continue
                t3_seen.add(tl)
                if len(t3_heap) < t3_cap:
                    heapq.heappush(t3_heap, (score, tl, rec))
                else:
                    heapq.heapreplace(t3_heap, (score, tl, rec))
    t3_heap.sort(key=lambda x: -x[0])
    for _, tl, rec in t3_heap:
        if tl not in seen_titles:
            seen_titles.add(tl)
            passages.append(rec)
    log(f"  [WIKI] Tier 3 kept: {len(t3_heap):,} Simple English Wikipedia leads")

    passages.extend(t1_sec_passages)
    sec_passages_kept = len(t1_sec_passages)
    t1_sec_articles = len(sec_t1_seen)
    rem_sec_cap = max(0, sec_article_cap - t1_sec_articles)
    non_t1_kept = 0
    if rem_sec_cap > 0 and sec_heap:
        sec_heap.sort(key=lambda x: -x[0])
        for _, _, sec_p in sec_heap[:rem_sec_cap]:
            passages.extend(sec_p)
            sec_passages_kept += len(sec_p)
            non_t1_kept += 1
    sec_articles_kept = t1_sec_articles + non_t1_kept
    log(
        f"  [WIKI] Key sections kept: {sec_passages_kept:,} passages from "
        f"{sec_articles_kept:,} articles ({t1_sec_articles:,} T1 + {non_t1_kept:,} longest enwiki26)"
    )

    return write_pack(out_p, passages)
