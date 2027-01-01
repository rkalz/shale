"""Structural Wikipedia lead chunking, infobox field extraction, and key-section parsing."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Set, Tuple

from _desktop_lib.rag_mining import GEO_STUB_RE, WS_RE

WIKI_SKIP_PREFIXES = (
    "list of ", "index of ", "outline of ", "timeline of ",
    "category:", "template:", "wikipedia:", "portal:", "file:", "help:",
)
SKIP_SECTION_EXACT = frozenset({
    "abstract", "references", "external links", "see also", "notes",
    "further reading", "bibliography", "sources", "footnotes", "gallery",
    "filmography", "discography", "track listing", "charts", "certifications",
    "personnel", "cast", "credits", "awards", "honors", "honours",
    "selected works", "selected publications", "citations", "works cited",
    "explanatory notes", "literature", "trivia", "links", "navigation",
})
_DISAMBIG_RE = re.compile(
    r"\b(may refer to|usually refer to|may also refer to|can refer to|most commonly refers to):\s*$",
    re.IGNORECASE,
)
_EMPTY_PAREN_RE = re.compile(r"\(\s*[,;]?\s*\)")
_URI_PREFIXES = ("http://", "https://", "www.", "file:", "image:")
_IMG_EXTS = (".svg", ".png", ".jpg", ".jpeg", ".webp", ".gif")


def clean_wiki_prose(text: str) -> str:
    s = (text or "").replace("\r", "").replace("<|endoftext|>", "").strip()
    if "%5B%5B" in s or "%5b%5b" in s:
        s = re.sub(r"%5[Bb]%5[Bb].*?%5[Dd]%5[Dd]", " ", s)
    if "{{{" in s:
        s = re.sub(r"\{\{\{[^}]*\}\}\}", " ", s)
    if "''" in s:
        s = s.replace("'''", "").replace("''", "")
    s = WS_RE.sub(" ", _EMPTY_PAREN_RE.sub("", s)).strip()
    return s.replace(" ,", ",").replace(" .", ".")


def clip_at_sentence(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind(". ", 0, max_chars)
    if cut >= max_chars // 2:
        return text[: cut + 1].strip()
    cut_sp = text.rfind(" ", 0, max_chars)
    return (text[:cut_sp] if cut_sp >= max_chars // 2 else text[:max_chars]).strip()


def split_wiki_lead_chunks(
    title: str,
    raw_text: str,
    max_chars: int = 768,
    max_chunks: int = 1,
) -> List[str]:
    """Split a Wikipedia lead into 1..max_chunks clean passages (`<= max_chars` total each)."""
    t = (title or "").strip().replace("<|endoftext|>", "")
    if not t or len(t) < 2:
        return []
    tl = t.lower()
    if tl.startswith(WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
        return []
    txt = (raw_text or "").replace("\r", "").replace("<|endoftext|>", "").strip()
    if not txt:
        return []
    m_sec = re.search(r"\n==+", txt)
    if m_sec:
        txt = txt[: m_sec.start()].strip()
    paras = [p.strip() for p in re.split(r"\n{2,}", txt) if p.strip()]
    if not paras:
        return []
    lead = clean_wiki_prose(" ".join(paras))
    if len(lead) < 90:
        return []
    if GEO_STUB_RE.search(lead[:320]) or _DISAMBIG_RE.search(lead[:240]):
        return []
    lead_low = lead[:280].lower()
    if any(m in lead_low for m in ("may refer to:", "usually refer to:", "may also refer to:", "can refer to:", "most commonly refers to:")):
        return []

    hdr0 = f"[Wiki | {t}] "
    cap0 = max_chars - len(hdr0)
    if cap0 < 80:
        return []
    c0 = clip_at_sentence(lead, cap0)
    if not c0:
        return []
    out = [f"{hdr0}{c0}"]

    if max_chunks <= 1:
        return out

    rem = lead[len(c0):].strip()
    hdr_cont = f"[Wiki | {t} \u2014 Overview] "
    if len(hdr_cont) > 158:
        return out
    cap_cont = max_chars - len(hdr_cont)
    if cap_cont < 120:
        return out
    for _ in range(max_chunks - 1):
        if len(rem) < 120:
            break
        ck = clip_at_sentence(rem, cap_cont)
        if not ck or len(ck) < 80:
            break
        out.append(f"{hdr_cont}{ck}")
        rem = rem[len(ck):].strip()
    return out


def extract_enwiki_lead_text(ab: object, sc_raw: object) -> str:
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
        if len(paras) >= 4:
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
                    if len(paras) >= 4:
                        return
        elif isinstance(node, list):
            for item in node:
                _walk(item)
                if len(paras) >= 4:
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


def extract_key_sections(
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
        sec_name = clean_wiki_prose(str(sec.get("name") or ""))
        sn_low = sec_name.lower()
        if not sec_name or sn_low in SKIP_SECTION_EXACT or sn_low.startswith("list of "):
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
        body = clean_wiki_prose(" ".join(picked))
        if len(body) < 80:
            continue
        hdr = f"[Wiki | {t} \u2014 {sec_name}] "
        if len(hdr) > 158:
            trim = max(8, 158 - len(f"[Wiki | {t} \u2014 ] "))
            hdr = f"[Wiki | {t} \u2014 {sec_name[:trim].rstrip()}] "
        body_cap = max_chars - len(hdr)
        if body_cap < 80:
            continue
        body = clip_at_sentence(body, body_cap)
        if len(hdr) + len(body) >= 80:
            out.append(f"{hdr}{body}")
    return out, total_prose_len


def _collect_infobox_fields(
    node: object,
    seen_names: Set[str],
    out_pairs: List[str],
) -> None:
    if isinstance(node, dict):
        if node.get("type") == "field":
            name = clean_wiki_prose(str(node.get("name") or ""))
            val = clean_wiki_prose(str(node.get("value") or ""))
            if 2 <= len(name) <= 40 and 2 <= len(val) <= 140:
                nf = name.casefold()
                if nf != val.casefold() and nf not in seen_names:
                    vl = val.lower()
                    if not vl.startswith(_URI_PREFIXES) and not vl.endswith(_IMG_EXTS):
                        seen_names.add(nf)
                        out_pairs.append(f"{name}: {val}")
            return
        for key in ("has_parts", "sections"):
            sub = node.get(key)
            if isinstance(sub, (dict, list)):
                _collect_infobox_fields(sub, seen_names, out_pairs)
    elif isinstance(node, list):
        for item in node:
            _collect_infobox_fields(item, seen_names, out_pairs)


def extract_infobox_card(title: str, ib_raw: object, max_chars: int = 768) -> Optional[str]:
    """Structurally serialize parsed enwiki26 infobox key/value fields into one compact card."""
    t = (title or "").strip().replace("<|endoftext|>", "")
    if not t or not ib_raw:
        return None
    try:
        boxes = json.loads(ib_raw) if isinstance(ib_raw, str) else ib_raw
    except Exception:
        return None
    if not isinstance(boxes, list) or not boxes:
        return None

    hdr = f"[Wiki | {t} \u2014 Facts] "
    if len(hdr) > 158:
        return None
    cap = max_chars - len(hdr)
    if cap < 80:
        return None

    seen_names: Set[str] = set()
    pairs: List[str] = []
    _collect_infobox_fields(boxes, seen_names, pairs)
    if len(pairs) < 3:
        return None

    chosen: List[str] = []
    cur_len = 0
    for pair in pairs:
        add_len = len(pair) + (2 if chosen else 0)
        if cur_len + add_len > cap:
            continue
        chosen.append(pair)
        cur_len += add_len
    if len(chosen) < 3:
        return None
    card = f"{hdr}{'; '.join(chosen)}"
    return card if len(card) >= 80 else None
