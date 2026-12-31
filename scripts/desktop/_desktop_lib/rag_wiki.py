"""Wikipedia Vital Articles + enwiki26 + Simple English Wikipedia pack builder."""

from __future__ import annotations

import concurrent.futures
import gzip
import heapq
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from _desktop_lib.rag_mining import DATA_DIR, RAW_ADDON, V7_DIR, log, write_pack
from _desktop_lib.rag_wiki_sections import (
    WIKI_SKIP_PREFIXES,
    extract_enwiki_lead_text,
    extract_infobox_card,
    extract_key_sections,
    split_wiki_lead_chunks,
)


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
                    if ti and not ti.lower().startswith(WIKI_SKIP_PREFIXES):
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


def build_rag_wiki_2026_v2(
    wiki_mb: float = 0.0,
    t2_cap: int = 800_000,
    t3_cap: int = 220_000,
    lead_max_chars: int = 768,
    sec_article_cap: int = 80_000,
    max_secs_per_article: int = 3,
    t2b_cap: int = 50_000,
    t2c_cap: int = 1_200_000,
    out_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Build clean Wikipedia lead + continuation + infobox + key-section pack."""
    import pyarrow.parquet as pq  # type: ignore

    _ = wiki_mb  # retained for CLI compatibility
    out_p = out_path if out_path is not None else (DATA_DIR / "rag_wiki_2026.txt")
    seen_titles: Set[str] = set()
    passages: List[str] = []

    t1_cache = RAW_ADDON / "enwiki_vital_leads.jsonl"
    t1_rows = _fetch_wiki_vital_leads(t1_cache)
    t1_kept = 0
    t1_cont_kept = 0
    t1_has_cont: Set[str] = set()
    for ti, ex in t1_rows:
        tl = ti.lower()
        if tl in seen_titles:
            continue
        chunks = split_wiki_lead_chunks(ti, ex, max_chars=lead_max_chars, max_chunks=3)
        if chunks:
            seen_titles.add(tl)
            passages.extend(chunks)
            t1_kept += 1
            if len(chunks) > 1:
                t1_cont_kept += len(chunks) - 1
                t1_has_cont.add(tl)
    log(f"  [WIKI] Tier 1 kept: {t1_kept:,} vital articles ({t1_kept + t1_cont_kept:,} passages, {t1_cont_kept:,} Overview continuations)")

    t1_titles: Set[str] = set(seen_titles)
    t1_ov_passages: List[str] = []
    t1_ib_passages: List[str] = []
    t1_sec_passages: List[str] = []
    sec_t1_seen: Set[str] = set()
    sec_heap: List[Tuple[int, str, List[str], List[str], Optional[str]]] = []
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
            for opt_col in ("abstract", "sections", "infoboxes", "number_of_characters"):
                if opt_col in avail:
                    cols.append(opt_col)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                names = tbl.column(title_col).to_pylist()
                abs_l = tbl.column("abstract").to_pylist() if "abstract" in cols else [""] * len(names)
                sec_l = tbl.column("sections").to_pylist() if "sections" in cols else [None] * len(names)
                ib_l = tbl.column("infoboxes").to_pylist() if "infoboxes" in cols else [None] * len(names)
                nc_l = tbl.column("number_of_characters").to_pylist() if "number_of_characters" in cols else [0] * len(names)
                for nm, ab, sc, ib, nc in zip(names, abs_l, sec_l, ib_l, nc_l):
                    ti = str(nm or "").strip()
                    if not ti:
                        continue
                    tl = ti.lower()
                    if tl.startswith(WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                        continue
                    is_t1 = tl in t1_titles
                    lead_raw: Optional[str] = None
                    if not is_t1 and tl not in t2_seen:
                        score = int(nc) if isinstance(nc, (int, float)) and nc > 0 else 0
                        if not (len(t2_heap) >= t2_cap and score > 0 and score <= t2_heap[0][0]):
                            lead_raw = extract_enwiki_lead_text(ab, sc)
                            if score <= 0:
                                score = len(lead_raw)
                            if not (len(t2_heap) >= t2_cap and score <= t2_heap[0][0]):
                                chunks = split_wiki_lead_chunks(ti, lead_raw, max_chars=lead_max_chars, max_chunks=1)
                                if chunks:
                                    t2_seen.add(tl)
                                    if len(t2_heap) < t2_cap:
                                        heapq.heappush(t2_heap, (score, tl, chunks[0]))
                                    else:
                                        heapq.heapreplace(t2_heap, (score, tl, chunks[0]))
                    if sec_article_cap <= 0 or max_secs_per_article <= 0:
                        continue
                    if is_t1:
                        if tl not in sec_t1_seen and (sc or ib):
                            sec_p, _ = extract_key_sections(ti, sc, max_secs=max_secs_per_article, max_chars=lead_max_chars) if sc else ([], 0)
                            ib_card = extract_infobox_card(ti, ib, max_chars=lead_max_chars) if ib else None
                            ov_p: List[str] = []
                            if tl not in t1_has_cont:
                                lr = lead_raw if lead_raw is not None else extract_enwiki_lead_text(ab, sc)
                                ov_p = split_wiki_lead_chunks(ti, lr, max_chars=lead_max_chars, max_chunks=2)[1:]
                            if sec_p or ib_card or ov_p:
                                sec_t1_seen.add(tl)
                                t1_ov_passages.extend(ov_p)
                                if ib_card:
                                    t1_ib_passages.append(ib_card)
                                t1_sec_passages.extend(sec_p)
                    elif tl not in sec_seen and sc:
                        if len(sec_heap) >= sec_article_cap and isinstance(sc, str) and len(sc) <= sec_heap[0][0]:
                            continue
                        sec_p, prose_len = extract_key_sections(ti, sc, max_secs=max_secs_per_article, max_chars=lead_max_chars)
                        if sec_p and prose_len > 0:
                            if len(sec_heap) < sec_article_cap or prose_len > sec_heap[0][0]:
                                ib_card = extract_infobox_card(ti, ib, max_chars=lead_max_chars) if ib else None
                                lr = lead_raw if lead_raw is not None else extract_enwiki_lead_text(ab, sc)
                                ov_p = split_wiki_lead_chunks(ti, lr, max_chars=lead_max_chars, max_chunks=2)[1:]
                                sec_seen.add(tl)
                                item = (prose_len, tl, sec_p, ov_p, ib_card)
                                if len(sec_heap) < sec_article_cap:
                                    heapq.heappush(sec_heap, item)
                                else:
                                    heapq.heapreplace(sec_heap, item)
        except Exception as e:
            log(f"  [WIKI-T2] Skipping {sp.name}: {e}")

    t2_heap.sort(key=lambda x: -x[0])
    for _, tl, rec in t2_heap:
        if tl not in seen_titles:
            seen_titles.add(tl)
            passages.append(rec)
    log(f"  [WIKI] Tier 2 kept: {len(t2_heap):,} enwiki26 leads")

    wm_path = V7_DIR / "raw" / "cp_wikimedia_0000.json.gz"
    t2b_kept = 0
    if t2b_cap > 0 and wm_path.exists():
        try:
            with gzip.open(wm_path, "rt", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if t2b_kept >= t2b_cap:
                        break
                    if '"wikipedia.com"' not in line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    meta = row.get("metadata") or {}
                    if meta.get("wiki") != "wikipedia.com":
                        continue
                    ti = str(meta.get("title") or "").strip()
                    if not ti:
                        continue
                    tl = ti.lower()
                    if tl in seen_titles or tl.startswith(WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                        continue
                    tx = str(row.get("text") or "").replace("\r", "").strip()
                    if tx.startswith(ti):
                        tx = tx[len(ti):].lstrip(" \t\n")
                    chunks = split_wiki_lead_chunks(ti, tx, max_chars=lead_max_chars, max_chunks=1)
                    if chunks:
                        seen_titles.add(tl)
                        passages.append(chunks[0])
                        t2b_kept += 1
        except Exception as e:
            log(f"  [WIKI-T2B] Skipping {wm_path.name}: {e}")
    log(f"  [WIKI] Tier 2b kept: {t2b_kept:,} cp_wikimedia English Wikipedia leads")

    t2c_dir = V7_DIR / "raw_enwiki_full" / "20231101.en"
    t2c_shards = sorted(t2c_dir.glob("train-*.parquet")) if t2c_dir.is_dir() else []
    t2c_heap: List[Tuple[int, str, str]] = []
    t2c_seen: Set[str] = set()
    if t2c_cap > 0 and t2c_shards:
        for sp in t2c_shards:
            try:
                pf = pq.ParquetFile(str(sp))
                for rg in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg, columns=["title", "text"])
                    for ti_raw, tx_raw in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist()):
                        ti = str(ti_raw or "").strip()
                        if not ti:
                            continue
                        tl = ti.lower()
                        if tl in seen_titles or tl in t2c_seen:
                            continue
                        if tl.startswith(WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                            continue
                        tx = str(tx_raw or "").strip()
                        score = len(tx)
                        if score < 180 or (len(t2c_heap) >= t2c_cap and score <= t2c_heap[0][0]):
                            continue
                        chunks = split_wiki_lead_chunks(ti, tx, max_chars=lead_max_chars, max_chunks=1)
                        if not chunks:
                            continue
                        t2c_seen.add(tl)
                        if len(t2c_heap) < t2c_cap:
                            heapq.heappush(t2c_heap, (score, tl, chunks[0]))
                        else:
                            heapq.heapreplace(t2c_heap, (score, tl, chunks[0]))
            except Exception as e:
                log(f"  [WIKI-T2C] Skipping {sp.name}: {e}")
        t2c_heap.sort(key=lambda x: -x[0])
        for _, tl, rec in t2c_heap:
            if tl not in seen_titles:
                seen_titles.add(tl)
                passages.append(rec)
    log(f"  [WIKI] Tier 2c kept: {len(t2c_heap):,} wikimedia/wikipedia 20231101.en leads ({len(t2c_shards)} shards)")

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
                if tl.startswith(WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                    continue
                score = len(tx)
                if len(t3_heap) >= t3_cap and score <= t3_heap[0][0]:
                    continue
                chunks = split_wiki_lead_chunks(ti, tx, max_chars=lead_max_chars, max_chunks=1)
                if not chunks:
                    continue
                t3_seen.add(tl)
                if len(t3_heap) < t3_cap:
                    heapq.heappush(t3_heap, (score, tl, chunks[0]))
                else:
                    heapq.heapreplace(t3_heap, (score, tl, chunks[0]))
    t3_heap.sort(key=lambda x: -x[0])
    for _, tl, rec in t3_heap:
        if tl not in seen_titles:
            seen_titles.add(tl)
            passages.append(rec)
    log(f"  [WIKI] Tier 3 kept: {len(t3_heap):,} Simple English Wikipedia leads")

    passages.extend(t1_ov_passages)
    passages.extend(t1_ib_passages)
    passages.extend(t1_sec_passages)
    ov_kept = len(t1_ov_passages)
    ib_kept = len(t1_ib_passages)
    sec_kept = len(t1_sec_passages)
    t1_sec_articles = len(sec_t1_seen)
    rem_sec_cap = max(0, sec_article_cap - t1_sec_articles)
    non_t1_kept = 0
    if rem_sec_cap > 0 and sec_heap:
        sec_heap.sort(key=lambda x: -x[0])
        for _, _, sec_p, ov_p, ib_card in sec_heap[:rem_sec_cap]:
            if ov_p:
                passages.extend(ov_p)
                ov_kept += len(ov_p)
            if ib_card:
                passages.append(ib_card)
                ib_kept += 1
            passages.extend(sec_p)
            sec_kept += len(sec_p)
            non_t1_kept += 1
    log(
        f"  [WIKI] Enrichment kept ({t1_sec_articles + non_t1_kept:,} articles: "
        f"{t1_sec_articles:,} T1 + {non_t1_kept:,} longest): "
        f"{ov_kept:,} Overview chunks, {ib_kept:,} Facts cards, {sec_kept:,} key-section passages"
    )
    return write_pack(out_p, passages)
