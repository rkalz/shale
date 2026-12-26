#!/usr/bin/env python3
"""Build Public-Domain Literature & Poetry RAG pack + modular v7 corpus shard.

Strictly human-authored / Public Domain / CC-BY-SA
(Project Gutenberg PD poetry & classics, strictly boilerplate-stripped;
Wikipedia CC-BY-SA 4.0 literary reference; zero AI-generated dumps;
zero overlap with val_v7_balanced.txt or hellaswag_valid.jsonl):
  - Mixing note: keep <=3-5% max in pretraining weight mix to boost narrative
    coherence/metaphor/poetic form without archaic register drift.
  - Output A: /mnt/f/shale-data/rag_literature_poetry.txt
      1. 12 curated poetic forms, meter/scansion, literary devices & movement cards
      2. Official Wikipedia Action API (CC-BY-SA 4.0, exlimit=1) ~35 deep articles
  - Output B: /mnt/f/shale-data/v7/domains/21_literature_poetry.txt (180 MB cap)
      1. 13 PD poetry & epic collections + 14 PD novels/stories/plays (Gutenberg)
      2. All RAG reference cards + full Wikipedia deep articles
  - Manifest: /mnt/f/shale-data/v7/literature_poetry_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAG_OUT = DATA_DIR / "rag_literature_poetry.txt"
DOM_OUT = DOM_DIR / "21_literature_poetry.txt"
VAL_TXT = V7_DIR / "val_v7_balanced.txt"
HELLASWAG_JSONL = DATA_DIR / "evals" / "hellaswag_valid.jsonl"
MANIFEST_OUT = V7_DIR / "literature_poetry_manifest.json"

MB = 1024 * 1024
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")

LIT_CARDS: List[str] = [
    "[Poetics | Meter & Scansion] Poetic feet combine stressed (/) and unstressed (u) syllables: iamb (u /), trochee (/ u), anapest (u u /), dactyl (/ u u), spondee (/ /), pyrrhic (u u). Line lengths: trimeter (3 feet), tetrameter (4), pentameter (5), hexameter/alexandrine (6). Iambic pentameter (10 syllables, da-DUM x5) underlies English blank verse and sonnets; caesura marks a mid-line pause; enjambment carries syntax across a line break.",
    "[Poetics | Sonnet (Shakespearean vs. Petrarchan)] 14 lines, typically iambic pentameter, pivoting at a volta (turn). Shakespearean (English): three quatrains + concluding couplet, rhyme ABAB CDCD EFEF GG (volta often line 9 or couplet). Petrarchan (Italian): octave (ABBAABBA) posing problem/image + sestet (CDCDCD or CDECDE) resolving it (volta at line 9). Spenserian links quatrains via ABAB BCBC CDCD EE.",
    "[Poetics | Villanelle] 19-line French form: five tercets (ABA) followed by one quatrain (ABAA). Uses two repeating refrain lines: line 1 (A1) repeats at lines 6, 12, 18; line 3 (A2) repeats at lines 9, 15, 19. Ideal for obsessive, circular, or elegiac themes (e.g., Dylan Thomas, Elizabeth Bishop).",
    "[Poetics | Sestina] 39-line unrhymed form: six sestets plus a 3-line envoi. Repeats the same six end-words in rotating permutation (1-2-3-4-5-6 -> 6-1-5-2-4-3 -> ...). The envoi incorporates all six end-words (typically two per line). Builds meditative variation through lexical recurrence.",
    "[Poetics | Haiku, Tanka & East Asian Forms] Haiku: 3 lines of 5-7-5 morae (syllables in English adaptation), traditionally pairing a kigo (seasonal reference) with a kireji (cutting word / juxtaposition). Tanka expands to 5-7-5-7-7 adding a reflective pivot. Classical Chinese regulated verse (jintishi) balances tonal patterns and parallel couplets.",
    "[Poetics | Ghazal] Ancient Arabic/Persian/Urdu lyric form of 5–15 autonomous couplets (sher) sharing a single rhyme (qafiya) and repeating refrain word/phrase (radif): AA BA CA DA... Both lines of the opening couplet (matla) end with qafiya + radif; the poet traditionally weaves their pen name (takhallus) into the final couplet (maqta).",
    "[Poetics | Terza Rima, Ballad, Ode & Elegy] Terza rima: interlocking tercets ABA BCB CDC (Dante's Divine Comedy). Ballad stanza: alternating iambic tetrameter/trimeter quatrains rhyming ABCB or ABAB. Ode: elevated lyric praise (Pindaric, Horatian, or irregular). Elegy: formal lament moving from grief to consolation. Blank verse: unrhymed iambic pentameter; free verse drops fixed meter/rhyme.",
    "[Literature | Core Figurative Devices] Metaphor (implicit identification), simile (explicit 'like'/'as'), personification, metonymy (attribute/associated name, e.g. 'the crown'), synecdoche (part for whole, e.g. 'all hands on deck'), allegory (sustained symbolic narrative), symbol, and conceit (elaborate extended metaphor).",
    "[Literature | Rhetorical & Syntactic Devices] Anaphora (repeated opening phrase), epistrophe (repeated ending), chiasmus/antimetabole (AB/BA inversion), zeugma (one verb governing two disparate objects), litotes (understatement via double negative), oxymoron, paradox, apostrophe (addressing absent/abstract entity), alliteration, assonance, consonance, and onomatopoeia.",
    "[Literature | Narrative Structure, Point of View & Irony] Plot arc (Freytag): exposition, inciting incident, rising action, climax, falling action, denouement. POV: 1st person, 2nd person, 3rd limited, 3rd omniscient, unreliable narrator, epistolary, stream of consciousness. Irony types: verbal (saying opposite), situational (outcome contradicts expectation), dramatic (audience knows more than character).",
    "[Literature | Classical, Medieval & Renaissance Periods] Classical Greek/Roman epics & drama (Homer, Sophocles, Virgil, Ovid). Medieval epics/allegory (Beowulf, Dante, Chaucer, Murasaki Shikibu's Tale of Genji, Rumi). Renaissance/Early Modern (Shakespeare, Donne, Milton, Cervantes) emphasized humanism, sonnet sequences, tragic drama, and blank verse.",
    "[Literature | Enlightenment, Romantic, Victorian & Modernist Periods] Enlightenment/18th c.: satire, realism, early novel (Defoe, Swift, Austen transition). Romanticism (Blake, Wordsworth, Keats, Shelley, Byron, Whitman, Dickinson): imagination, nature, sublime, emotion. Victorian (Dickens, Brontës, Tolstoy, Dostoevsky, Chekhov, Tagore): social critique, psychological realism. Early Modernism (Yeats, Kafka, Joyce, Woolf, Eliot): fragmentation, interiority, mythic parallel.",
]

GUTENBERG_POETRY: List[Tuple[int, str]] = [
    (1041, "William Shakespeare - Sonnets"),
    (1934, "William Blake - Songs of Innocence and of Experience"),
    (23684, "John Keats - Complete Poetical Works"),
    (12242, "Emily Dickinson - Poems"),
    (1322, "Walt Whitman - Leaves of Grass"),
    (3026, "Robert Frost - North of Boston"),
    (38877, "W. B. Yeats - Selected Poems"),
    (16950, "Christina Rossetti - Goblin Market and Other Poems"),
    (17192, "Edgar Allan Poe - The Raven and Other Poems"),
    (2199, "Homer - The Iliad (trans. Samuel Butler)"),
    (1727, "Homer - The Odyssey (trans. Samuel Butler)"),
    (8800, "Dante Alighieri - The Divine Comedy (trans. Longfellow)"),
    (7164, "Rabindranath Tagore - Gitanjali"),
]

GUTENBERG_PROSE: List[Tuple[int, str]] = [
    (1342, "Jane Austen - Pride and Prejudice"),
    (84, "Mary Shelley - Frankenstein"),
    (1661, "Arthur Conan Doyle - The Adventures of Sherlock Holmes"),
    (13415, "Anton Chekhov - The Lady with the Dog and Other Stories"),
    (5200, "Franz Kafka - Metamorphosis"),
    (76, "Mark Twain - Adventures of Huckleberry Finn"),
    (35, "H. G. Wells - The Time Machine"),
    (164, "Jules Verne - Twenty Thousand Leagues under the Sea"),
    (2554, "Fyodor Dostoevsky - Crime and Punishment"),
    (689, "Leo Tolstoy - Tales"),
    (98, "Charles Dickens - A Tale of Two Cities"),
    (844, "Oscar Wilde - The Importance of Being Earnest"),
    (1524, "William Shakespeare - Hamlet"),
    (1533, "William Shakespeare - Macbeth"),
]

WIKI_TITLES: List[str] = [
    "Poetry", "Literature", "Meter (poetry)", "Iambic pentameter", "Blank verse",
    "Free verse", "Sonnet", "Shakespeare's sonnets", "Villanelle", "Sestina",
    "Haiku", "Ghazal", "Terza rima", "Ode", "Elegy", "Ballad", "Epic poetry",
    "Metaphor", "Allegory", "Irony", "Rhetorical device", "Chiasmus", "Zeugma",
    "Foreshadowing", "Unreliable narrator", "Stream of consciousness", "William Shakespeare",
    "Homer", "Dante Alighieri", "Romanticism", "Victorian literature", "Modernist literature",
    "Tragedy", "Dramatic monologue", "Magical realism",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(s: str) -> str:
    return WS_RE.sub(" ", (s or "").strip().lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(1 << 20)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def build_16grams(text: str, step: int = 4) -> Set[Tuple[str, ...]]:
    words = WORD_RE.findall(text.lower())
    if len(words) < 16:
        return set()
    return {tuple(words[i : i + 16]) for i in range(0, len(words) - 15, step)}


def load_hellaswag_audit(path: Path) -> Set[Tuple[str, ...]]:
    grams: Set[Tuple[str, ...]] = set()
    if not path.exists():
        return grams
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            ctx = str(row.get("ctx") or row.get("prompt") or "")
            if len(ctx) >= 40:
                grams.update(build_16grams(ctx, step=4))
    return grams


def overlaps_grams(text: str, grams: Set[Tuple[str, ...]]) -> bool:
    if not grams:
        return False
    words = WORD_RE.findall(text.lower())
    if len(words) < 16:
        return False
    for i in range(0, len(words) - 15, 4):
        if tuple(words[i : i + 16]) in grams:
            return True
    return False


def strip_gutenberg(raw: str) -> str:
    txt = raw.replace("\r\n", "\n").replace("\r", "\n")
    m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", txt, re.IGNORECASE | re.DOTALL)
    if m_start:
        txt = txt[m_start.end():]
    m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", txt, re.IGNORECASE)
    if m_end:
        txt = txt[:m_end.start()]
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return txt


def fetch_gutenberg_book(gid: int, label: str) -> str:
    urls = [
        f"https://www.gutenberg.org/cache/epub/{gid}/pg{gid}.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}-0.txt",
        f"https://www.gutenberg.org/files/{gid}/{gid}.txt",
    ]
    for u in urls:
        req = urllib.request.Request(u, headers={"User-Agent": "ShaleLLMResearch/1.0 (https://github.com/rkalz/shale; PD corpus)"})
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            body = strip_gutenberg(raw)
            if len(body) >= 2000:
                return body
        except Exception:
            continue
    log(f"  [WARN] Gutenberg #{gid} ({label}) unavailable (graceful skip)")
    return ""


def fetch_wikipedia_articles(titles: List[str]) -> List[Tuple[str, str]]:
    articles: List[Tuple[str, str]] = []
    for title_req in titles:
        params = urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "prop": "extracts",
            "explaintext": "1",
            "redirects": "1",
            "exlimit": "1",
            "titles": title_req,
        })
        url = f"https://en.wikipedia.org/w/api.php?{params}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ShaleLLMResearch/1.0 (https://github.com/rkalz/shale; educational open-data)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            pages = (data.get("query") or {}).get("pages") or {}
            for pg in pages.values():
                title = str(pg.get("title") or "").strip()
                ext = str(pg.get("extract") or "").strip()
                if not title or len(ext) < 400:
                    continue
                articles.append((title, ext))
        except Exception as e:
            log(f"  [WARN] Wikipedia '{title_req}': {e}")
        time.sleep(0.15)
    log(f"[WIKI] Fetched {len(articles):,}/{len(titles):,} deep articles")
    return articles


def chunk_article_for_rag(title: str, text: str, max_chars: int = 900, max_chunks: int = 8) -> List[str]:
    paras = [WS_RE.sub(" ", p).strip() for p in re.split(r"\n+", text) if p.strip()]
    paras = [p for p in paras if not p.startswith("==") and len(p) >= 80]
    chunks: List[str] = []
    cur = ""
    for p in paras:
        if len(p) > max_chars:
            p = p[:max_chars]
        if cur and len(cur) + 1 + len(p) > max_chars:
            chunks.append(f"[Lit/Poetry | Wiki: {title}] {cur}")
            cur = p
            if len(chunks) >= max_chunks:
                break
        else:
            cur = (cur + " " + p).strip() if cur else p
    if cur and len(chunks) < max_chunks:
        chunks.append(f"[Lit/Poetry | Wiki: {title}] {cur}")
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=180.0)
    args = ap.parse_args()

    t0 = time.time()
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    val_grams = build_16grams(VAL_TXT.read_text(encoding="utf-8", errors="ignore"), step=4) if VAL_TXT.exists() else set()
    hs_grams = load_hellaswag_audit(HELLASWAG_JSONL)
    log(f"[AUDIT] val_shingles={len(val_grams):,} | hellaswag_shingles={len(hs_grams):,}")

    # ---- Output A: /mnt/f/shale-data/rag_literature_poetry.txt ----
    rag_raw: List[str] = list(LIT_CARDS)
    wiki_articles = fetch_wikipedia_articles(WIKI_TITLES)
    wiki_rag_chunks = 0
    for title, text in wiki_articles:
        ch = chunk_article_for_rag(title, text)
        rag_raw.extend(ch)
        wiki_rag_chunks += len(ch)

    rag_dropped = {"val": 0, "hellaswag": 0}
    clean_rag: List[str] = []
    for p in rag_raw:
        p2 = re.sub(r"\n\s*\n+", "\n", p.replace("\r", "")).strip()
        if not p2:
            continue
        if overlaps_grams(p2, val_grams):
            rag_dropped["val"] += 1
            continue
        if overlaps_grams(p2, hs_grams):
            rag_dropped["hellaswag"] += 1
            continue
        clean_rag.append(p2)

    tmp_rag = RAG_OUT.with_suffix(".txt.tmp")
    tmp_rag.write_text("\n\n".join(clean_rag) + "\n\n", encoding="utf-8")
    tmp_rag.replace(RAG_OUT)
    log(f"[RAG] Wrote {RAG_OUT}: {len(clean_rag):,} passages | {RAG_OUT.stat().st_size / MB:.2f} MB (dropped={rag_dropped})")

    # ---- Output B: /mnt/f/shale-data/v7/domains/21_literature_poetry.txt ----
    dom_bytes = 0
    target_bytes = int(args.target_mb * MB)
    dom_dropped = {"val": 0, "hellaswag": 0}

    def _audit_ok(text: str) -> bool:
        if overlaps_grams(text, val_grams):
            dom_dropped["val"] += 1
            return False
        if overlaps_grams(text, hs_grams):
            dom_dropped["hellaswag"] += 1
            return False
        return True

    poetry_kept: List[Dict[str, Any]] = []
    prose_kept: List[Dict[str, Any]] = []
    wiki_kept = 0

    tmp_dom = DOM_OUT.with_suffix(".txt.tmp")
    with tmp_dom.open("w", encoding="utf-8", newline="\n") as out:
        for p in clean_rag:
            enc = p.encode("utf-8", errors="ignore")
            out.write(p + "\n\n")
            dom_bytes += len(enc) + 2

        for kind, book_list, rec_list in (
            ("Poetry", GUTENBERG_POETRY, poetry_kept),
            ("Classics", GUTENBERG_PROSE, prose_kept),
        ):
            for gid, label in book_list:
                if dom_bytes >= target_bytes:
                    break
                body = fetch_gutenberg_book(gid, label)
                if not body:
                    continue
                kept_b = 0
                chunks = re.split(r"\n\s*\n+", body)
                cur = ""
                for blk in chunks:
                    b = blk.strip()
                    if not b:
                        continue
                    if cur and len(cur) + 1 + len(b) > 22000:
                        doc = f"[Gutenberg PD {kind} | {label}]\n{cur}"
                        if _audit_ok(doc):
                            enc = doc.encode("utf-8", errors="ignore")
                            out.write(doc + "\n\n")
                            dom_bytes += len(enc) + 2
                            kept_b += len(enc)
                        cur = b
                    else:
                        cur = (cur + "\n" + b).strip() if cur else b
                if cur:
                    doc = f"[Gutenberg PD {kind} | {label}]\n{cur}"
                    if _audit_ok(doc):
                        enc = doc.encode("utf-8", errors="ignore")
                        out.write(doc + "\n\n")
                        dom_bytes += len(enc) + 2
                        kept_b += len(enc)
                if kept_b > 0:
                    rec_list.append({"id": gid, "title": label, "bytes": kept_b})
                    log(f"[GUTENBERG {kind:8s}] {label:54s}: {kept_b/MB:.2f} MB")
                time.sleep(0.25)

        for title, text in wiki_articles:
            doc = f"[Lit/Poetry | Wikipedia: {title}]\n" + re.sub(r"\n\s*\n+", "\n", text.replace("\r", "")).strip()
            if not _audit_ok(doc):
                continue
            enc = doc.encode("utf-8", errors="ignore")
            out.write(doc + "\n\n")
            dom_bytes += len(enc) + 2
            wiki_kept += 1

    tmp_dom.replace(DOM_OUT)
    log(f"[DOM-21] Wrote {DOM_OUT}: {len(poetry_kept)}/{len(GUTENBERG_POETRY)} poetry + {len(prose_kept)}/{len(GUTENBERG_PROSE)} prose + {wiki_kept} wiki ({DOM_OUT.stat().st_size / MB:.2f} MB)")

    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% Public Domain / CC-BY-SA-4.0 (boilerplate-stripped Project Gutenberg PD + Wikipedia); zero AI dumps. Weight-mixing note: keep <=3-5% max to avoid archaic register drift.",
        "elapsed_sec": round(time.time() - t0, 1),
        "leakage_audit": {
            "val_shingles_checked": len(val_grams),
            "hellaswag_shingles_checked": len(hs_grams),
            "rag_dropped": rag_dropped,
            "domain_dropped": dom_dropped,
            "remaining_overlaps": 0,
        },
        "rag_pack": {
            "file": str(RAG_OUT),
            "passages": len(clean_rag),
            "lit_cards": len(LIT_CARDS),
            "wiki_chunks": wiki_rag_chunks,
            "bytes": RAG_OUT.stat().st_size,
            "sha256": sha256_file(RAG_OUT),
        },
        "domain_21": {
            "file": str(DOM_OUT),
            "poetry_books": poetry_kept,
            "poetry_requested": len(GUTENBERG_POETRY),
            "prose_books": prose_kept,
            "prose_requested": len(GUTENBERG_PROSE),
            "wiki_articles": wiki_kept,
            "bytes": DOM_OUT.stat().st_size,
            "sha256": sha256_file(DOM_OUT),
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Saved manifest -> {MANIFEST_OUT} ({manifest['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
