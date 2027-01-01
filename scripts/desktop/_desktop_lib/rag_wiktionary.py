"""Open English Wiktionary definitions, idioms, proverbs, and phrases RAG pack builder.

Streams Kaikki.org wiktextract English JSONL (CC-BY-SA 4.0) line-by-line over HTTP
without writing a multi-GB raw dump to disk. Falls back to the English Wiktionary
MediaWiki API for idioms/proverbs/phrases if Kaikki streaming is unavailable.
"""

from __future__ import annotations

import gzip
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from _desktop_lib.rag_mining import DATA_DIR, MB, WS_RE, log, write_pack

KAIKKI_URL = "https://kaikki.org/dictionary/English/kaikki.org-dictionary-English.jsonl"
WIKT_API_URL = "https://en.wiktionary.org/w/api.php"
USER_AGENT = "ShaleRAGBuilder/1.0 (https://github.com/rkalz/shale; educational offline RAG)"

PRIORITY_POS = frozenset({"phrase", "proverb"})
MULTIWORD_POS = frozenset({"verb", "noun", "adj", "adv", "prep_phrase", "intj", "conj", "phrase", "proverb"})
SINGLEWORD_POS = frozenset({"noun", "verb", "adj", "adv"})
PRIORITY_TAGS = frozenset({"idiomatic", "proverb", "slang", "figurative", "colloquial", "metaphor", "humorous"})
SKIP_TAGS = frozenset({"obsolete", "archaic", "historical", "dated", "misspelling", "form-of", "alt-of", "nonstandard"})

_FORM_OF_RE = re.compile(
    r"^(?:plural|singular|past(?: participle)?|present(?: participle)?|third-person singular|"
    r"simple past|alternative (?:spelling|form)|misspelling|inflection|gerund|"
    r"comparative|superlative|diminutive|abbreviation|initialism|clipping|contraction|"
    r"obsolete|archaic|dated)\s+(?:of|form of)\b",
    re.IGNORECASE,
)
_REF_NOISE_RE = re.compile(r"\[\[([^\|\]]+\|)?([^\]]+)\]\]|\{\{[^}]*\}\}|<[^>]+>")


def clean_gloss(text: str, max_chars: int = 180) -> str:
    s = (text or "").replace("\r", " ").replace("\n", " ").replace("<|endoftext|>", "")
    s = _REF_NOISE_RE.sub(lambda m: m.group(2) if m.group(2) else " ", s)
    s = s.replace("'''", "").replace("''", "")
    s = WS_RE.sub(" ", s).strip(" ;:,.")
    if len(s) > max_chars:
        cut = s.rfind(" ", 0, max_chars)
        s = (s[:cut] if cut >= max_chars // 2 else s[:max_chars]).strip(" ;:,.")
    return s


def classify_and_format_entry(obj: Dict[str, object]) -> Optional[Tuple[int, str, str]]:
    """Return (tier, dedup_key, passage): 0=idiom/proverb, 1=multi-word phrase, 2=single word."""
    if obj.get("lang_code") != "en" and obj.get("lang") != "English":
        return None
    word = str(obj.get("word") or "").strip()
    pos = str(obj.get("pos") or "").strip().lower()
    if not word or len(word) < 2 or len(word) > 64 or "\n" in word or "\t" in word:
        return None
    if word.startswith(("Appendix:", "Category:", "Template:", "Wiktionary:", "Thread:")):
        return None
    senses = obj.get("senses")
    if not isinstance(senses, list) or not senses:
        return None

    is_multi = " " in word
    has_priority_tag = False
    glosses: List[str] = []
    for sense in senses:
        if not isinstance(sense, dict):
            continue
        tags_raw = sense.get("tags") or []
        tags = {str(t).lower() for t in tags_raw if isinstance(t, str)}
        if tags & PRIORITY_TAGS:
            has_priority_tag = True
        if sense.get("form_of") or sense.get("alt_of"):
            continue
        if tags & SKIP_TAGS and not (tags & PRIORITY_TAGS):
            continue
        gs = sense.get("glosses") or []
        if not isinstance(gs, list) or not gs:
            continue
        raw_g = str(gs[0] or "").strip()
        if not raw_g or _FORM_OF_RE.match(raw_g):
            continue
        cg = clean_gloss(raw_g, max_chars=170)
        if len(cg) >= 8 and cg.lower() not in {x.lower() for x in glosses}:
            glosses.append(cg)
        if len(glosses) >= 3:
            break

    if not glosses:
        return None

    tier = -1
    if pos in PRIORITY_POS or has_priority_tag:
        tier = 0
    elif is_multi and pos in MULTIWORD_POS and len(word.split()) <= 10:
        tier = 1
    elif not is_multi and pos in SINGLEWORD_POS and 3 <= len(word) <= 22 and word.isalpha():
        if len(senses) >= 2 or bool(obj.get("etymology_text")):
            tier = 2
    if tier < 0:
        return None

    pos_lbl = pos.replace("_", " ") if pos else "term"
    body = "; ".join(glosses)
    passage = f"[Wiktionary | {word}] {word} ({pos_lbl}): {body}"
    if not passage.endswith((".", "!", "?")):
        passage += "."
    if len(passage) > 460:
        passage = passage[:457].rsplit(" ", 1)[0].rstrip(" ;:,.") + "."
    if len(passage) < 42:
        return None
    return tier, f"{word.lower()}|{pos_lbl}", passage


def _reservoir_add(buf: List[str], seen_n: int, cap: int, item: str, rng: random.Random) -> int:
    seen_n += 1
    if len(buf) < cap:
        buf.append(item)
    else:
        j = rng.randrange(seen_n)
        if j < cap:
            buf[j] = item
    return seen_n


def _stream_kaikki_entries(
    tier1_bytes_cap: int,
    tier2_bytes_cap: int,
    max_lines: int = 2_500_000,
    timeout_sec: int = 30,
    max_wall_sec: float = 240.0,
) -> Tuple[List[str], List[str], List[str]]:
    """Stream Kaikki A-Z: keep ALL tier-0 idioms/proverbs; reservoir-sample tier-1 & tier-2."""
    rng = random.Random(20261840)
    t0_list: List[str] = []
    t1_list: List[str] = []
    t2_list: List[str] = []
    seen: Set[str] = set()
    b0 = 0
    n1_seen = 0
    n2_seen = 0
    t1_item_cap = max(500, tier1_bytes_cap // 180)
    t2_item_cap = max(500, tier2_bytes_cap // 180)
    t0_wall = time.time()
    req = urllib.request.Request(KAIKKI_URL, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        stream = gzip.GzipFile(fileobj=resp) if resp.headers.get("Content-Encoding", "").lower() == "gzip" else resp
        for i, raw in enumerate(stream):
            if i >= max_lines or (time.time() - t0_wall) > max_wall_sec:
                break
            if not raw:
                break
            try:
                obj = json.loads(raw.decode("utf-8", errors="ignore"))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            res = classify_and_format_entry(obj)
            if res is None:
                continue
            tier, dkey, passage = res
            if dkey in seen:
                continue
            seen.add(dkey)
            if tier == 0:
                t0_list.append(passage)
                b0 += len(passage.encode("utf-8")) + 2
            elif tier == 1:
                n1_seen = _reservoir_add(t1_list, n1_seen, t1_item_cap, passage, rng)
            elif tier == 2:
                n2_seen = _reservoir_add(t2_list, n2_seen, t2_item_cap, passage, rng)
            if (i + 1) % 200_000 == 0:
                log(f"  [WIKT] Scanned {i + 1:,} lines | T0={len(t0_list):,} ({b0 / MB:.2f} MB) | T1={len(t1_list):,}/{n1_seen:,} | T2={len(t2_list):,}/{n2_seen:,} | {time.time() - t0_wall:.1f}s")
    log(f"  [WIKT] Stream done in {time.time() - t0_wall:.1f}s | T0={len(t0_list):,} ({b0 / MB:.2f} MB) | T1={len(t1_list):,} (of {n1_seen:,}) | T2={len(t2_list):,} (of {n2_seen:,})")
    return t0_list, t1_list, t2_list


def _wikt_api_json(params: Dict[str, str], timeout: int = 20) -> Optional[Dict[str, object]]:
    qs = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(f"{WIKT_API_URL}?{qs}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def _fetch_wikt_api_idioms(target_bytes: int) -> List[str]:
    """Fallback: fetch A–Z English idioms/proverbs via Wikimedia API (zero hardcoded titles)."""
    cats = (
        "Category:English_idioms",
        "Category:English_proverbs",
        "Category:English_phrases",
        "Category:English_phrasal_verbs",
    )
    titles: List[str] = []
    seen_t: Set[str] = set()
    for cat in cats:
        cmcont: Optional[str] = None
        for _ in range(18):
            params: Dict[str, str] = {"action": "query", "list": "categorymembers", "cmtitle": cat, "cmnamespace": "0", "cmlimit": "500"}
            if cmcont:
                params["cmcontinue"] = cmcont
            data = _wikt_api_json(params)
            if not data:
                break
            for m in (data.get("query") or {}).get("categorymembers") or []:  # type: ignore[union-attr]
                ti = str(m.get("title") or "").strip()
                if ti and ti.lower() not in seen_t and not ti.startswith(("Appendix:", "Category:")):
                    seen_t.add(ti.lower())
                    titles.append(ti)
            cont = data.get("continue") or {}
            cmcont = cont.get("cmcontinue") if isinstance(cont, dict) else None
            if not cmcont:
                break
    log(f"  [WIKT-API] Discovered {len(titles):,} A-Z idiom/proverb/phrase titles")
    out: List[str] = []
    got = 0
    for i in range(0, len(titles), 20):
        if got >= target_bytes:
            break
        batch = titles[i : i + 20]
        data = _wikt_api_json({
            "action": "query", "prop": "extracts", "explaintext": "1",
            "exintro": "1", "exchars": "420", "exlimit": "max", "titles": "|".join(batch),
        })
        if not data:
            continue
        pages = (data.get("query") or {}).get("pages") or {}  # type: ignore[union-attr]
        for pg in pages.values():  # type: ignore[union-attr]
            if not isinstance(pg, dict) or "missing" in pg:
                continue
            ti = str(pg.get("title") or "").strip()
            raw_ex = str(pg.get("extract") or "")
            m_en = re.search(r"==\s*English\s*==\s*(.+?)(?=\n==\s*[A-Z]|\Z)", raw_ex, re.S)
            ex_src = m_en.group(1) if m_en else raw_ex
            ex_src = re.sub(r"===+\s*[^=]+\s*===+", " ", ex_src)
            ex = clean_gloss(ex_src, max_chars=260)
            if ti and len(ex) >= 24:
                p = f"[Wiktionary | {ti}] {ti}: {ex}."
                out.append(p)
                got += len(p.encode("utf-8")) + 2
    log(f"  [WIKT-API] Fetched {len(out):,} idiom/proverb passages ({got / MB:.2f} MB)")
    return out


def build_rag_wiktionary_idioms(
    out_path: Optional[Path] = None,
    target_mb: float = 12.5,
    tier1_share: float = 0.45,
) -> Dict[str, object]:
    """Build rag_wiktionary_idioms.txt (full A-Z CC-BY-SA 4.0 idioms, phrases & definitions)."""
    out_p = out_path if out_path is not None else (DATA_DIR / "rag_wiktionary_idioms.txt")
    target_bytes = int(max(6.0, min(18.0, target_mb)) * MB)
    t1_cap = int(target_bytes * tier1_share)
    t2_cap = max(int(2.0 * MB), target_bytes - t1_cap)

    passages: List[str] = []
    # Stream full Kaikki English JSONL A-Z first so all idioms/proverbs are captured organically.
    try:
        log(f"  [WIKT] Streaming full Kaikki English Wiktionary JSONL A-Z (T0=all, T1~{t1_cap/MB:.1f} MB, T2~{t2_cap/MB:.1f} MB)")
        t0_l, t1_l, t2_l = _stream_kaikki_entries(tier1_bytes_cap=t1_cap, tier2_bytes_cap=t2_cap, max_wall_sec=240.0)
        passages.extend(t0_l)
        passages.extend(t1_l)
        passages.extend(t2_l)
    except Exception as exc:
        log(f"  [WIKT] Kaikki stream failed ({exc}); falling back to MediaWiki API")

    if len(passages) < 5000:
        try:
            api_t1 = _fetch_wikt_api_idioms(target_bytes=target_bytes)
            seen_hdr = {p.split("]", 1)[0].lower() for p in passages}
            for p in api_t1:
                if p.split("]", 1)[0].lower() not in seen_hdr:
                    passages.append(p)
        except Exception as exc:
            log(f"  [WIKT-API] Idiom API fallback failed ({exc})")

    if not passages:
        raise RuntimeError("Wiktionary extraction yielded 0 passages from both Kaikki and MediaWiki API")
    return write_pack(out_p, passages)
