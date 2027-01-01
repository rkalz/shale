#!/usr/bin/env python3
"""Clean and normalize Shale `rag_*.txt` packs in place (idempotent, atomic).

Generalized structural rules across active packs (skips `rag_wiki.txt` and `rag_shale_codebase.txt`):
  1. Replace stray `<|endoftext|>` delimiters with `\\n\\n`.
  2. Strip stray MediaWiki section prefixes before `[Source | Title]` headers and
     ensure every passage starts with a clean `[Source | Title]` header.
  3. Pack-aware markup scrubbing:
     - Prose/encyclopedia packs: strip nested `{{...}}` templates, URL-encoded MediaWiki
       template fragments, `Infobox` lines, `cite web/news/book/journal` metadata,
       `thumb|`, `File:`/`Image:` links, wiki table syntax, wiki italics `''`, and HTML.
     - Code/CLI/docs packs (`rag_cli_dev.txt`, `rag_code_se.txt`, `rag_shale_docs.txt`):
       decode HTML entities and strip stray HTML wrapper tags without damaging code.
  4. Strip sentences containing StackExchange/forum meta-chatter boilerplate.
  5. Group tiny `[Dictionary | ...]` entries in `rag_reference_almanac.txt` into compact
     glossary chunks (`350-680` chars) and drop junk `<80`-char stubs.
  6. Split `>768`-char passages at sentence/line boundaries (`max_chars=720`), repeating
     the `[Source | Title]` header on continuation chunks so runtime never truncates mid-fact.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path
from typing import Dict, List, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
SKIP_PACKS = {"rag_wiki.txt", "rag_shale_codebase.txt"}
CODE_LIKE_PACKS = {"rag_cli_dev.txt", "rag_code_se.txt", "rag_shale_docs.txt"}

PACK_LABELS: Dict[str, str] = {
    "rag_ancient_linguistics.txt": "Ancient-Ling",
    "rag_astronomy.txt": "Astronomy",
    "rag_cli_dev.txt": "CLI-Dev",
    "rag_code_se.txt": "StackExchange",
    "rag_cpu_isa.txt": "CPU-ISA",
    "rag_crypto_math.txt": "Crypto-Math",
    "rag_econ_finance.txt": "Econ-Finance",
    "rag_ethics_philosophy.txt": "Ethics-Phil",
    "rag_everyday_extended.txt": "Everyday",
    "rag_frontier_blogs_local.txt": "Frontier-Blog",
    "rag_howto.txt": "HowTo",
    "rag_ietf_rfcs.txt": "IETF-RFC",
    "rag_literature_poetry.txt": "Literature",
    "rag_llm_research.txt": "LLM-Research",
    "rag_local_custom.txt": "Local",
    "rag_medicine_biomed.txt": "Medicine",
    "rag_reference_almanac.txt": "Almanac",
    "rag_retro_sdks.txt": "Retro-SDK",
    "rag_shale_docs.txt": "Shale Docs",
    "rag_sports.txt": "Sports",
    "rag_stem_oer.txt": "STEM-OER",
    "rag_systems_hw_fpga.txt": "Systems-HW",
    "rag_urban_crime_homelessness.txt": "CrimeHomeless",
    "rag_us_law.txt": "US Law",
    "rag_weather_meteorology.txt": "Weather",
    "rag_wiki_2026.txt": "Wiki",
    "rag_wiktionary_idioms.txt": "Wiktionary",
    "rag_world_religions.txt": "WorldReligions",
    "rag_zoning_construction.txt": "Zoning",
}

FORUM_META_RE = re.compile(
    r"(?:don'?t have (?:enough |the )?reputation|"
    r"reputation to (?:comment|post|upvote|vote)|"
    r"not sure (?:my|if the) title is|"
    r"sorry if this is a (?:stupid|basic|duplicate) question|"
    r"(?:marked|closed|closing|flagged) as (?:a )?duplicate|"
    r"\b(?:up|down)vot(?:e|ed|es|ing)\b|"
    r"\baccepted answer\b|"
    r"\baccept (?:my|this|the) answer\b|"
    r"\bflag this (?:post|question|answer)\b|"
    r"closed as off[- ]topic|"
    r"off[- ]topic for stack\s*(?:overflow|exchange)|"
    r"\bstack\s*(?:overflow|exchange) (?:community|moderators?|policy)\b)",
    re.IGNORECASE,
)

_EQ_PREFIX_HDR_RE = re.compile(r"^\s*=+[^=\n]{1,120}=+\s*(\[[^\]]+\])")
_LEAD_HDR_RE = re.compile(r"^(\[[^\]]{2,160}\])\s*(.*)$", re.DOTALL)
_URL_ENC_TPL_RE = re.compile(r"%5B%5B[^\s]{10,}|%7B%7B[^\s]{6,}", re.IGNORECASE)
_REF_TAG_RE = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/?>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"</?(?:ref|div|span|br|table|tr|td|th|thead|tbody|p|small|sup|sub|center|font|gallery|nowiki|math)\b[^>]*/?>", re.IGNORECASE)
_HTML_ENT_RE = re.compile(r"&(?:nbsp|amp|lt|gt|quot|#\d+|#x[0-9a-fA-F]+);")
_MEDIA_LINK_RE = re.compile(r"\[\[(?:File|Image|Category):[^\]]+\]\]", re.IGNORECASE)
_MEDIA_INLINE_RE = re.compile(r"(?:\bthumb\||\b(?:File|Image):[^\s|]+(?:\|[^\n]{0,80})?)", re.IGNORECASE)
_INFOBOX_RE = re.compile(r"\bInfobox\s+[A-Za-z0-9_]+[^\n]*", re.IGNORECASE)
_CITE_TPL_RE = re.compile(r"\bcite\s+(?:web|news|book|journal)\b[^.|;\n]{0,160}", re.IGNORECASE)
_WIKI_TABLE_RE = re.compile(r"\{\|[^\n]*|\|-\s*|\|\||\|\}", re.IGNORECASE)
_LATEX_DISP_RE = re.compile(r"\{\\displaystyle[^}]*\}")
_DICT_HDR_RE = re.compile(r"^\[Dictionary\s*\|\s*([^\]]+)\]\s*(.*)$", re.DOTALL)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _strip_nested_braces(text: str, keep_single_math: bool = False) -> str:
    """Remove MediaWiki `{{...}}` / `{{{...}}}` template blocks iteratively."""
    out = text
    for _ in range(5):
        nxt = re.sub(r"\{\{[^{}]*\}\}", " ", out)
        if nxt == out:
            break
        out = nxt
    if not keep_single_math:
        out = out.replace("{{", " ").replace("}}", " ")
    return out


def _strip_forum_sentences(text: str) -> str:
    if not FORUM_META_RE.search(text):
        return text
    out_lines: List[str] = []
    for ln in text.split("\n"):
        if not FORUM_META_RE.search(ln):
            out_lines.append(ln)
            continue
        sents = _SENT_SPLIT_RE.split(ln)
        kept = [s for s in sents if not FORUM_META_RE.search(s)]
        if kept:
            out_lines.append(" ".join(kept))
    return "\n".join(out_lines)


def _decode_safe_html(text: str) -> str:
    text = _REF_TAG_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    if _HTML_ENT_RE.search(text):
        text = _HTML_ENT_RE.sub(lambda m: html.unescape(m.group(0)), text)
    return text


def _clean_prose_body(body: str) -> str:
    s = _URL_ENC_TPL_RE.sub(" ", body)
    s = _LATEX_DISP_RE.sub(" ", s)
    s = _strip_nested_braces(s)
    s = _MEDIA_LINK_RE.sub(" ", s)
    s = _MEDIA_INLINE_RE.sub(" ", s)
    s = _INFOBOX_RE.sub(" ", s)
    s = _CITE_TPL_RE.sub(" ", s)
    s = _WIKI_TABLE_RE.sub(" ", s)
    s = s.replace("'''", "").replace("''", "")
    s = _decode_safe_html(s)
    # Strip leftover unbalanced double/triple braces after template removal
    s = s.replace("{{", " ").replace("}}", " ")
    s = _strip_forum_sentences(s)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n")]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()


def _clean_code_body(body: str) -> str:
    s = _decode_safe_html(body)
    s = _strip_forum_sentences(s)
    lines = [ln.rstrip() for ln in s.split("\n")]
    return "\n".join(ln for ln in lines if ln.strip()).strip()


def _clean_header(hdr: str) -> str:
    h = re.sub(r"\s+", " ", hdr).strip()
    h = h.replace("{{", "").replace("}}", "").replace("''", "")
    h = _decode_safe_html(h)
    h = re.sub(r"\s+", " ", h).strip()
    if len(h) > 150:
        h = h[:149].rstrip() + "]"
    return h


def _derive_header(pack_name: str, body: str) -> str:
    label = PACK_LABELS.get(pack_name, pack_name.replace("rag_", "").replace(".txt", ""))
    first_ln = body.split("\n", 1)[0].strip()
    m_eq = re.match(r"^=+\s*([^=\n]{2,80}?)\s*=+", first_ln)
    if m_eq:
        title = m_eq.group(1).strip()
    else:
        clause = re.split(r"[.!?\n]", first_ln, maxsplit=1)[0].strip()
        words = clause.split()[:8]
        title = " ".join(words).rstrip(" ,;:-")
    title = re.sub(r"[\[\]]+", "", title).strip() or "Reference"
    return f"[{label} | {title[:70]}]"


def _split_long_passage(hdr: str, body: str, max_chars: int = 768) -> List[str]:
    """Chunk passage cleanly so each emitted `[Header]\\n<body>` is <= max_chars."""
    full = f"{hdr}\n{body}"
    if len(full) <= max_chars:
        return [full]
    budget = max(180, min(680, max_chars - len(hdr) - 1))
    # Prefer line splits for structured code/almanac packs, sentence splits for prose
    units: List[str] = []
    for ln in body.split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        if len(ln) <= budget:
            units.append(ln)
            continue
        sents = _SENT_SPLIT_RE.split(ln)
        for sent in sents:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= budget:
                units.append(sent)
            else:
                # Hard word-boundary fallback for giant run-on lines
                words = sent.split()
                cur: List[str] = []
                cur_len = 0
                for w in words:
                    if len(w) > budget:
                        w = w[:budget]
                    if cur and cur_len + len(w) + 1 > budget:
                        units.append(" ".join(cur))
                        cur = [w]
                        cur_len = len(w)
                    else:
                        cur.append(w)
                        cur_len += len(w) + (1 if cur_len else 0)
                if cur:
                    units.append(" ".join(cur))

    chunks: List[str] = []
    cur_u: List[str] = []
    cur_l = 0
    for u in units:
        sep = 1 if cur_u else 0
        if cur_u and cur_l + sep + len(u) > budget:
            chunks.append(f"{hdr}\n" + " ".join(cur_u))
            cur_u = [u]
            cur_l = len(u)
        else:
            cur_u.append(u)
            cur_l += sep + len(u)
    if cur_u:
        tail = " ".join(cur_u)
        chunks.append(f"{hdr}\n{tail}")
    # Merge tiny trailing orphan chunk if it fits inside max_chars
    if len(chunks) >= 2 and len(chunks[-1]) < 80:
        prev_body = chunks[-2].split("\n", 1)[1]
        tail_body = chunks[-1].split("\n", 1)[1]
        merged = f"{hdr}\n{prev_body} {tail_body}"
        if len(merged) <= max_chars:
            chunks[-2] = merged
            chunks.pop()
        else:
            chunks.pop()
    return chunks


def _group_dictionary_entries(entries: List[Tuple[str, str]], max_chars: int = 740) -> List[str]:
    """Pack short `[Dictionary | word]` entries into compact glossary chunks."""
    out: List[str] = []
    batch: List[Tuple[str, str]] = []
    cur_len = 0
    hdr_reserve = 56
    for word, defn in entries:
        line = f"{word}: {defn}" if not defn.lower().startswith(word.lower() + ":") else defn
        if batch and cur_len + len(line) + 3 > (max_chars - hdr_reserve):
            w0, w1 = batch[0][0], batch[-1][0]
            hdr = f"[Almanac | Dictionary: {w0[:20]}-{w1[:20]}]"
            body = " | ".join(d if d.lower().startswith(w.lower() + ":") else f"{w}: {d}" for w, d in batch)
            full = f"{hdr}\n{body}"
            if len(full) >= 80:
                out.append(full[:max_chars])
            batch = []
            cur_len = 0
        batch.append((word, defn))
        cur_len += len(line) + 3
    if batch:
        w0, w1 = batch[0][0], batch[-1][0]
        hdr = f"[Almanac | Dictionary: {w0[:20]}-{w1[:20]}]"
        body = " | ".join(d if d.lower().startswith(w.lower() + ":") else f"{w}: {d}" for w, d in batch)
        full = f"{hdr}\n{body}"
        if len(full) >= 80:
            out.append(full[:max_chars])
    return out


def clean_pack(path: Path, max_chars: int = 768) -> Dict[str, int]:
    raw = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    eot_replaced = raw.count("<|endoftext|>")
    if eot_replaced:
        raw = raw.replace("<|endoftext|>", "\n\n")
    blocks = [b.strip() for b in re.split(r"\n{2,}", raw) if b.strip()]
    is_code_like = path.name in CODE_LIKE_PACKS
    is_almanac = path.name == "rag_reference_almanac.txt"

    out_passages: List[str] = []
    dict_entries: List[Tuple[str, str]] = []
    dropped_stubs = 0
    headers_added = 0
    split_chunks_added = 0

    for blk in blocks:
        # Flush leading `= Article =  [Source | Title]` prefix
        m_eqp = _EQ_PREFIX_HDR_RE.match(blk)
        if m_eqp:
            blk = blk[m_eqp.start(1) :].strip()

        if is_almanac:
            m_dict = _DICT_HDR_RE.match(blk)
            if m_dict and len(blk) < 220:
                w = m_dict.group(1).strip()
                d = re.sub(r"\s+", " ", _clean_prose_body(m_dict.group(2))).strip()
                if w and d:
                    dict_entries.append((w, d))
                continue

        m_hdr = _LEAD_HDR_RE.match(blk)
        if m_hdr:
            hdr = _clean_header(m_hdr.group(1))
            body = m_hdr.group(2).strip()
        else:
            body = blk
            hdr = _derive_header(path.name, body)
            headers_added += 1

        body = _clean_code_body(body) if is_code_like else _clean_prose_body(body)
        if not body:
            dropped_stubs += 1
            continue
        # Strip repeated leading `= Title =` if it remained in body
        body = re.sub(r"^=+\s*[^=\n]{1,100}\s*=+\s*", "", body).strip()
        if not body:
            dropped_stubs += 1
            continue

        # Also avoid bare junk brackets like `]` or `NAME: foo` stubs
        if len(f"{hdr}\n{body}") < 80:
            dropped_stubs += 1
            continue

        chunks = _split_long_passage(hdr, body, max_chars=max_chars)
        if len(chunks) > 1:
            split_chunks_added += len(chunks) - 1
        for ch in chunks:
            if len(ch) >= 80:
                out_passages.append(ch)
            else:
                dropped_stubs += 1

    if dict_entries:
        out_passages.extend(_group_dictionary_entries(dict_entries, max_chars=max_chars))

    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text("\n\n".join(out_passages) + ("\n\n" if out_passages else ""), encoding="utf-8", newline="\n")
    tmp.replace(path)

    return {
        "in_blocks": len(blocks),
        "out_passages": len(out_passages),
        "eot_replaced": eot_replaced,
        "headers_added": headers_added,
        "split_chunks_added": split_chunks_added,
        "dropped_stubs": dropped_stubs,
        "dict_grouped": len(dict_entries),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Clean and normalize rag_*.txt packs in place.")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--max-chars", type=int, default=768)
    args = ap.parse_args()

    ddir = Path(args.data_dir)
    packs = [p for p in sorted(ddir.glob("rag_*.txt")) if p.name not in SKIP_PACKS]
    tot_in = 0
    tot_out = 0
    tot_eot = 0
    tot_hdr = 0
    tot_split = 0
    tot_stub = 0
    for p in packs:
        st = clean_pack(p, max_chars=args.max_chars)
        tot_in += st["in_blocks"]
        tot_out += st["out_passages"]
        tot_eot += st["eot_replaced"]
        tot_hdr += st["headers_added"]
        tot_split += st["split_chunks_added"]
        tot_stub += st["dropped_stubs"]
        if st["eot_replaced"] or st["headers_added"] or st["split_chunks_added"] or st["dropped_stubs"] or st["dict_grouped"]:
            print(
                f"  [CLEAN] {p.name:<32} {st['in_blocks']:>6} -> {st['out_passages']:>6} "
                f"| eot={st['eot_replaced']} hdr+={st['headers_added']} split+={st['split_chunks_added']} "
                f"stub-={st['dropped_stubs']} dict={st['dict_grouped']}"
            )
    print(
        f"[RAG-CLEAN-DONE] packs={len(packs)} in={tot_in:,} out={tot_out:,} "
        f"eot_replaced={tot_eot} hdr_added={tot_hdr} split_added={tot_split} stubs_dropped={tot_stub}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
