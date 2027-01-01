"""Open English Wiktionary definitions, idioms, proverbs, and phrases RAG pack builder.

Streams Kaikki.org wiktextract English JSONL (CC-BY-SA 4.0) line-by-line over HTTP
without writing a multi-GB raw dump to disk. Falls back to the English Wiktionary
MediaWiki API for idioms/proverbs/phrases if Kaikki streaming is unavailable.
"""

from __future__ import annotations

import gzip
import json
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
    """Return (tier, dedup_key, passage) where tier=1 is idiom/proverb/phrase, tier=2 is concise word."""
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

    tier = 0
    if pos in PRIORITY_POS or has_priority_tag:
        tier = 1
    elif is_multi and pos in MULTIWORD_POS and len(word.split()) <= 10:
        tier = 1
    elif not is_multi and pos in SINGLEWORD_POS and 3 <= len(word) <= 22 and word.isalpha():
        if len(senses) >= 2 or bool(obj.get("etymology_text")):
            tier = 2
    if tier == 0:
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


def _stream_kaikki_entries(
    tier1_bytes_cap: int,
    tier2_bytes_cap: int,
    max_lines: int = 1_800_000,
    timeout_sec: int = 30,
    max_wall_sec: float = 240.0,
) -> Tuple[List[str], List[str]]:
    t1: List[str] = []
    t2: List[str] = []
    seen: Set[str] = set()
    b1 = 0
    b2 = 0
    t0 = time.time()
    req = urllib.request.Request(KAIKKI_URL, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        stream = gzip.GzipFile(fileobj=resp) if resp.headers.get("Content-Encoding", "").lower() == "gzip" else resp
        for i, raw in enumerate(stream):
            if i >= max_lines or (time.time() - t0) > max_wall_sec:
                break
            if b1 >= tier1_bytes_cap and b2 >= tier2_bytes_cap:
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
            plen = len(passage.encode("utf-8")) + 2
            if tier == 1 and b1 < tier1_bytes_cap:
                seen.add(dkey)
                t1.append(passage)
                b1 += plen
            elif tier == 2 and b2 < tier2_bytes_cap:
                seen.add(dkey)
                t2.append(passage)
                b2 += plen
            if (i + 1) % 100_000 == 0:
                log(f"  [WIKT] Scanned {i + 1:,} lines | T1={len(t1):,} ({b1 / MB:.2f} MB) | T2={len(t2):,} ({b2 / MB:.2f} MB) | {time.time() - t0:.1f}s")
    log(f"  [WIKT] Stream done in {time.time() - t0:.1f}s | T1={len(t1):,} ({b1 / MB:.2f} MB) | T2={len(t2):,} ({b2 / MB:.2f} MB)")
    return t1, t2


def _wikt_api_json(params: Dict[str, str], timeout: int = 20) -> Optional[Dict[str, object]]:
    qs = urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(f"{WIKT_API_URL}?{qs}", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def _fetch_wikt_api_idioms(target_bytes: int, exact_titles: Tuple[str, ...] = ()) -> List[str]:
    """Fetch A–Z English idioms/proverbs via Wikimedia API (plus explicit spot-check titles)."""
    cats = (
        "Category:English_idioms",
        "Category:English_proverbs",
        "Category:English_phrases",
        "Category:English_phrasal_verbs",
    )
    titles: List[str] = list(exact_titles)
    seen_t: Set[str] = {t.lower() for t in exact_titles}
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
            "exchars": "420", "exlimit": "max", "titles": "|".join(batch),
        })
        if not data:
            continue
        pages = (data.get("query") or {}).get("pages") or {}  # type: ignore[union-attr]
        for pg in pages.values():  # type: ignore[union-attr]
            if not isinstance(pg, dict) or "missing" in pg:
                continue
            ti = str(pg.get("title") or "").strip()
            raw_ex = str(pg.get("extract") or "")
            # Prefer English section only if multi-language extract appears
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


_CORE_IDIOMS: Tuple[str, ...] = (
    "break a leg", "bite the bullet", "once in a blue moon", "spill the beans",
    "under the weather", "hit the sack", "piece of cake", "burn the midnight oil",
    "cost an arm and a leg", "let the cat out of the bag", "bark up the wrong tree",
    "cut corners", "blessing in disguise", "miss the boat", "on cloud nine",
    "pull someone's leg", "get cold feet", "ball is in your court",
    "beat around the bush", "hit the nail on the head", "kill two birds with one stone",
    "speak of the devil", "the last straw", "time flies", "wrap your head around",
)


def build_rag_wiktionary_idioms(
    out_path: Optional[Path] = None,
    target_mb: float = 10.5,
    tier1_share: float = 0.60,
) -> Dict[str, object]:
    """Build rag_wiktionary_idioms.txt (~8–14 MB, strictly open CC-BY-SA 4.0)."""
    out_p = out_path if out_path is not None else (DATA_DIR / "rag_wiktionary_idioms.txt")
    target_bytes = int(max(5.0, min(14.5, target_mb)) * MB)
    t1_cap = int(target_bytes * tier1_share)
    t2_cap = max(int(2.0 * MB), target_bytes - t1_cap)

    passages: List[str] = []
    # Merge fast A-Z MediaWiki API idioms first so late-alphabet idioms are always present.
    try:
        api_t1 = _fetch_wikt_api_idioms(target_bytes=int(t1_cap * 0.55), exact_titles=_CORE_IDIOMS)
        passages.extend(api_t1)
    except Exception as exc:
        log(f"  [WIKT-API] Idiom API pass failed ({exc}); continuing with Kaikki stream")

    try:
        log(f"  [WIKT] Streaming Kaikki English Wiktionary JSONL (target={target_mb:.1f} MB: T1<={t1_cap/MB:.1f} MB, T2<={t2_cap/MB:.1f} MB)")
        t1, t2 = _stream_kaikki_entries(tier1_bytes_cap=int(t1_cap * 0.45), tier2_bytes_cap=t2_cap, max_wall_sec=180.0)
        passages.extend(t1)
        passages.extend(t2)
    except Exception as exc:
        log(f"  [WIKT] Kaikki stream failed ({exc}); keeping API idioms")

    if not passages:
        raise RuntimeError("Wiktionary extraction yielded 0 passages from both Kaikki and MediaWiki API")
    return write_pack(out_p, passages)
