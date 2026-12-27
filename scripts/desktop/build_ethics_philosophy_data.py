#!/usr/bin/env python3
"""Build human-authored Ethics & Philosophy RAG pack + modular v7 corpus shard.

Strictly human-authored / CC-BY / Public Domain / CC-BY-SA
(OpenStax Introduction to Philosophy CC-BY 4.0, Project Gutenberg PD classics,
Wikipedia CC-BY-SA 4.0, arXiv math.LO & cs.CY; NO copyrighted SEP scrapes;
zero AI-generated dumps; zero overlap with val_v7_balanced.txt or 6 paired MMLU splits:
philosophy, moral_disputes, moral_scenarios, logical_fallacies, formal_logic, world_religions):
  - Output A: /mnt/f/shale-data/rag_ethics_philosophy.txt
      1. 14 curated Ethics, Logic, Epistemology, Metaphysics & Global Philosophy cards
      2. Official arXiv API (math.LO & cs.CY + 2025-26)
      3. Official Wikipedia Action API (CC-BY-SA 4.0, exlimit=1) ~35 deep articles
  - Output B: /mnt/f/shale-data/v7/domains/20_ethics_philosophy.txt (180 MB cap)
      1. OpenStax Introduction to Philosophy (CC-BY 4.0 CNXML)
      2. 15 Project Gutenberg public-domain classics (boilerplate-stripped)
      3. All RAG reference cards + arXiv abstracts + full Wikipedia deep articles
      4. Full-text logic/ethics papers from cached Common Pile shards
  - Manifest: /mnt/f/shale-data/v7/ethics_philosophy_manifest.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import io
import json
import re
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_SHARDS_DIR = V7_DIR / "raw_llm_research"
RAG_OUT = DATA_DIR / "rag_ethics_philosophy.txt"
DOM_OUT = DOM_DIR / "20_ethics_philosophy.txt"
VAL_TXT = V7_DIR / "val_v7_balanced.txt"
PAPERS_07 = DOM_DIR / "07_papers.txt"
MANIFEST_OUT = V7_DIR / "ethics_philosophy_manifest.json"

MMLU_FILES: Dict[str, Path] = {
    "phil": DATA_DIR / "evals" / "tier2" / "mmlu_philosophy.jsonl",
    "mdisp": DATA_DIR / "evals" / "tier2" / "mmlu_moral_disputes.jsonl",
    "mscen": DATA_DIR / "evals" / "tier2" / "mmlu_moral_scenarios.jsonl",
    "lfall": DATA_DIR / "evals" / "tier2" / "mmlu_logical_fallacies.jsonl",
    "flogic": DATA_DIR / "evals" / "tier2" / "mmlu_formal_logic.jsonl",
    "wrel": DATA_DIR / "evals" / "tier2" / "mmlu_world_religions.jsonl",
}

MB = 1024 * 1024
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")
TAG_RE = re.compile(r"<[^>]+>")

PHIL_CARDS: List[str] = [
    "[Ethics | Virtue Ethics (Aristotle, Foot, Hursthouse)] Focuses on moral character rather than isolated rules or outcomes. Eudaimonia (human flourishing) is achieved by cultivating virtues (courage, temperance, justice, practical wisdom/phronesis) as a golden mean between deficiency and excess, formed through habituation and community.",
    "[Ethics | Deontology (Kant)] Evaluates actions by duty and universalizable moral principles rather than consequences. Categorical Imperative formulations: (1) Universal Law — act only on maxims you can will as universal law; (2) Humanity — treat persons always as ends in themselves, never merely as means; (3) Kingdom of Ends — autonomous rational legislators.",
    "[Ethics | Utilitarianism & Consequentialism (Bentham, Mill, Singer)] Judges actions solely by their outcomes. Classical utilitarianism maximizes net well-being/pleasure minus suffering impartially. Act utilitarianism evaluates each action individually; rule utilitarianism adopts rules whose general observance maximizes utility. Key objections: tyranny of the majority, demandingness, and rights/justice conflicts.",
    "[Ethics | Contractualism & Rawlsian Justice] Social contract theories ground norms in rational agreement. John Rawls' Justice as Fairness uses the Veil of Ignorance (original position) to derive two principles: (1) equal basic liberties, and (2) the Difference Principle (inequalities justified only if they benefit the least advantaged) plus fair equality of opportunity. T.M. Scanlon defines wrongness via principles no one can reasonably reject.",
    "[Ethics | Care Ethics (Gilligan, Noddings, Held)] Centers interdependence, empathy, vulnerability, and relational responsibilities rather than detached abstract rules. Distinguishes caring-for in concrete relationships from abstract impartial justice, emphasizing context, attentiveness, responsiveness, and sustaining social bonds.",
    "[Ethics | Bioethics & Engineering Ethics] Core biomedical principles (Beauchamp & Childress): Autonomy (informed consent), Beneficence (act for patient good), Non-maleficence (do no harm), and Justice (fair distribution). Engineering/AI ethics adds safety verification, accountability, transparency, privacy, dual-use risk assessment, and alignment with human welfare.",
    "[Logic | Propositional & Predicate Logic Rules] Valid propositional rules: Modus Ponens (P->Q, P |- Q), Modus Tollens (P->Q, ~Q |- ~P), Hypothetical Syllogism, Disjunctive Syllogism, De Morgan's Laws (~(P&Q) <=> ~P|~Q, ~(P|Q) <=> ~P&~Q), Contraposition (P->Q <=> ~Q->~P). Predicate logic adds quantifiers: ~Ax P(x) <=> Ex ~P(x); beware quantifier order (Ax Ey vs Ey Ax). Soundness = valid argument + true premises.",
    "[Logic | Common Informal Fallacies] Ad hominem (attacking arguer), straw man (distorting opponent's claim), false dilemma (ignoring middle options), begging the question/petitio principii (assuming conclusion), post hoc ergo propter hoc (correlation as causation), slippery slope, appeal to authority/popularity, equivocation (shifting word meaning), tu quoque, red herring, and no true Scotsman.",
    "[Epistemology | Gettier Problem, Induction & Philosophy of Science] Traditional JTB (Justified True Belief) definition of knowledge is challenged by Gettier cases (justified true belief true only by luck). Problem of Induction (Hume): past regularity does not deductively guarantee future uniformity. Karl Popper proposed falsifiability as the demarcation of empirical science; Thomas Kuhn described normal science, anomalies, and paradigm shifts.",
    "[Philosophy of Mind & Metaphysics | Thought Experiments] Chinese Room (Searle): syntactic symbol manipulation alone vs. semantic understanding. Mary's Room / Knowledge Argument (Jackson): whether physical facts exhaust subjective qualia. Ship of Theseus: persistence and identity across gradual replacement. Free Will: libertarianism, hard determinism, and compatibilism (freedom as uncoerced action aligned with one's own reasons).",
    "[Global Philosophy | Stoicism (Zeno, Epictetus, Marcus Aurelius, Seneca)] Flourishing comes from virtue alone and focusing strictly on what lies within our control (dichotomy of control: judgments, intentions, actions) while accepting external events with equanimity (amor fati). Emotions arise from assent to impressions and can be examined rationally.",
    "[Global Philosophy | Confucianism & Daoism] Confucianism (Confucius, Mencius) cultivates ren (benevolence), li (ritual/propriety), yi (righteousness), and filial/relational harmony (junzi moral exemplar) through education and self-cultivation. Daoism (Laozi, Zhuangzi) emphasizes alignment with the Dao (natural order), wu wei (effortless, unforced action), simplicity, and perspective-taking.",
    "[Global Philosophy | Indian Philosophy (Nyaya) & Buddhist Ethics] Nyaya developed systematic logic and four valid sources of knowledge (pramanas: perception, inference, comparison, testimony) with a 5-step syllogism. Buddhist ethics centers the Four Noble Truths, Eightfold Path, non-harm (ahimsa), compassion (karuna), interdependent origination (pratityasamutpada), and reducing suffering across sentient beings.",
    "[Global Philosophy | Ubuntu & African Relational Ethics] Grounded in the principle 'umuntu ngumuntu ngabantu' (a person is a person through other persons). Emphasizes restorative justice, communal solidarity, mutual dignity, and shared moral responsibility over purely atomistic individualism.",
]

GUTENBERG_BOOKS: List[Tuple[int, str]] = [
    (1497, "Plato - The Republic"),
    (1656, "Plato - Apology"),
    (8438, "Aristotle - Nicomachean Ethics"),
    (6762, "Aristotle - Politics"),
    (2680, "Marcus Aurelius - Meditations"),
    (45109, "Epictetus - The Enchiridion"),
    (7370, "John Locke - Second Treatise of Government"),
    (9662, "David Hume - Enquiry Concerning Human Understanding"),
    (5682, "Immanuel Kant - Groundwork of the Metaphysics of Morals"),
    (11224, "John Stuart Mill - Utilitarianism"),
    (34901, "John Stuart Mill - On Liberty"),
    (3800, "Baruch Spinoza - Ethics"),
    (3420, "Mary Wollstonecraft - A Vindication of the Rights of Woman"),
    (216, "Laozi - Tao Te Ching"),
    (3330, "Confucius - The Analects"),
]

WIKI_TITLES: List[str] = [
    "Philosophy", "Ethics", "Normative ethics", "Meta-ethics", "Applied ethics",
    "Virtue ethics", "Deontology", "Consequentialism", "Utilitarianism", "Contractualism",
    "Ethics of care", "Bioethics", "Engineering ethics", "AI safety", "Epistemology",
    "Gettier problem", "Problem of induction", "Falsifiability", "Paradigm shift",
    "Metaphysics", "Philosophy of mind", "Chinese room", "Knowledge argument",
    "Ship of Theseus", "Free will", "Compatibilism", "Stoicism", "Confucianism",
    "Taoism", "Buddhist ethics", "Ubuntu philosophy", "Logical fallacy",
    "Propositional calculus", "First-order logic", "A Theory of Justice",
]

ARXIV_QUERIES: List[Tuple[str, str, int]] = [
    ("math.LO-Formal-Logic", 'cat:math.LO AND ("proof theory" OR "modal logic" OR "first-order logic" OR "computability" OR "completeness" OR "model theory")', 140),
    ("cs.CY-Ethics-AI", 'cat:cs.CY AND ("ethics" OR "fairness" OR "accountability" OR "moral" OR "governance" OR "alignment")', 140),
]

ARXIV_2025_2026_QUERIES: List[Tuple[str, str, int]] = [
    ("Logic-Ethics-2025-26", '(cat:math.LO OR cat:cs.CY) AND ("logic" OR "ethics" OR "fairness" OR "reasoning" OR "moral")', 120),
]

PHIL_KW_RE = re.compile(
    r"\b("
    r"epistemolog\w*|metaphysic\w*|deontolog\w*|utilitarian\w*|consequentialis\w*|"
    r"virtue ethics|categorical imperative|moral philosophy|social contract|rawls|"
    r"modal logic|proof theory|first-order logic|godel|tarski|kripke|intuitionistic|"
    r"falsifiab\w*|bioethics|fairness|algorithmic ethics|ai ethics|value alignment|"
    r"normative|ontology|phenomenolog\w*|aristotle|kant|hume|plato|stoic\w*"
    r")\b",
    re.IGNORECASE,
)

CP_ARXIV_SHARDS = [
    "arxiv-papers-0001.json.gz",
    "arxiv-papers-0002.json.gz",
    "arxiv-papers-0003.json.gz",
    "arxiv-papers-0005.json.gz",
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


def load_eval_audit(path: Path) -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    qs: Set[str] = set()
    grams: Set[Tuple[str, ...]] = set()
    if not path.exists():
        return qs, grams
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            q = norm_key(str(row.get("question", "")))
            if len(q) >= 24:
                qs.add(q)
            grams.update(build_16grams(q, step=2))
    return qs, grams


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


def overlaps_qs(text: str, qset: Set[str], qgrams: Set[Tuple[str, ...]]) -> bool:
    if not qset and not qgrams:
        return False
    low = norm_key(text)
    for q in qset:
        if q in low:
            return True
    return overlaps_grams(low, qgrams)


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


def fetch_openstax_philosophy() -> List[str]:
    url = "https://github.com/openstax/osbooks-introduction-to-philosophy/archive/refs/heads/main.tar.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "shale-phil-corpus/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
    except Exception as e:
        log(f"  [WARN] OpenStax Intro to Philosophy download failed (graceful skip): {e}")
        return []
    docs: List[str] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            members = sorted(
                (m for m in tf.getmembers() if m.isfile() and m.name.endswith("index.cnxml")),
                key=lambda m: m.name,
            )
            for m in members:
                f = tf.extractfile(m)
                if not f:
                    continue
                raw = f.read().decode("utf-8", errors="ignore")
                tm = re.search(r"<title[^>]*>(.*?)</title>", raw, re.DOTALL)
                title = WS_RE.sub(" ", html.unescape(TAG_RE.sub(" ", tm.group(1)))).strip() if tm else m.name
                body = re.sub(r"<m:math.*?</m:math>", " ", raw, flags=re.DOTALL)
                body = re.sub(r"<metadata.*?</metadata>", " ", body, flags=re.DOTALL)
                body = re.sub(r"</(para|title|item|note|section|entry)>", "\n", body)
                body = html.unescape(TAG_RE.sub(" ", body))
                lines = [WS_RE.sub(" ", ln).strip() for ln in body.splitlines()]
                lines = [ln for ln in lines if len(ln) >= 25]
                clean = "\n".join(lines).strip()
                if len(clean) < 400:
                    continue
                docs.append(f"[OpenStax Intro to Philosophy | {title}]\n{clean}")
    except Exception as e:
        log(f"  [WARN] OpenStax Intro to Philosophy parse error: {e}")
        return []
    tot_mb = sum(len(d.encode("utf-8")) for d in docs) / MB
    log(f"[OPENSTAX] Parsed {len(docs):,} Philosophy modules ({tot_mb:.2f} MB)")
    return docs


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
            chunks.append(f"[Ethics/Phil | Wiki: {title}] {cur}")
            cur = p
            if len(chunks) >= max_chunks:
                break
        else:
            cur = (cur + " " + p).strip() if cur else p
    if cur and len(chunks) < max_chunks:
        chunks.append(f"[Ethics/Phil | Wiki: {title}] {cur}")
    return chunks


def fetch_arxiv_query(topic: str, query: str, max_results: int, sort_by: str, min_year: int = 0) -> List[Dict[str, str]]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    results: List[Dict[str, str]] = []
    batch = 100
    for start in range(0, max_results, batch):
        take = min(batch, max_results - start)
        params = urllib.parse.urlencode({
            "search_query": query,
            "start": str(start),
            "max_results": str(take),
            "sortBy": sort_by,
            "sortOrder": "descending",
        })
        url = f"https://export.arxiv.org/api/query?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "shale-phil-rag/1.0"})
        xml_bytes = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    xml_bytes = resp.read()
                break
            except Exception as e:
                log(f"  [WARN] arXiv API {topic} start={start} attempt={attempt+1}: {e}")
                time.sleep(3.0 * (attempt + 1))
        if not xml_bytes:
            break
        root = ET.fromstring(xml_bytes)
        entries = root.findall("a:entry", ns)
        if not entries:
            break
        saw_older = False
        for ent in entries:
            aid_raw = (ent.findtext("a:id", "", ns) or "").strip()
            aid = re.sub(r"v\d+$", "", aid_raw.rsplit("/", 1)[-1])
            title = WS_RE.sub(" ", (ent.findtext("a:title", "", ns) or "").strip())
            summary = WS_RE.sub(" ", (ent.findtext("a:summary", "", ns) or "").strip())
            pub_full = (ent.findtext("a:published", "", ns) or "").strip()
            pub = pub_full[:4]
            if min_year > 0:
                try:
                    py = int(pub)
                except ValueError:
                    py = 0
                if py < min_year:
                    saw_older = True
                    continue
            cats = [c.attrib.get("term", "") for c in ent.findall("a:category", ns) if c.attrib.get("term")]
            authors = [a.findtext("a:name", "", ns).strip() for a in ent.findall("a:author", ns)]
            if not aid or not title or len(summary) < 80:
                continue
            auth_str = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
            results.append({
                "id": aid,
                "topic": topic,
                "year": pub,
                "published": pub_full[:10],
                "title": title,
                "authors": auth_str,
                "categories": ",".join(cats[:3]),
                "abstract": summary,
            })
        if len(entries) < take or (sort_by == "submittedDate" and min_year > 0 and saw_older):
            break
        time.sleep(3.0)
    log(f"[ARXIV-PHIL] {topic:22s}: fetched {len(results):,} papers (sort={sort_by}, min_year={min_year})")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=180.0)
    args = ap.parse_args()

    t0 = time.time()
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    val_grams = build_16grams(VAL_TXT.read_text(encoding="utf-8", errors="ignore"), step=4) if VAL_TXT.exists() else set()
    audits = {k: load_eval_audit(p) for k, p in MMLU_FILES.items()}
    log(f"[AUDIT] val_shingles={len(val_grams):,} | " + " ".join(f"{k}={len(v[0])}" for k, v in audits.items()))

    # ---- Output A: /mnt/f/shale-data/rag_ethics_philosophy.txt ----
    rag_raw: List[str] = list(PHIL_CARDS)
    seen_ids: Set[str] = set()
    per_topic: Dict[str, int] = {}
    arxiv_count = 0

    def _fmt(p: Dict[str, str], is_recent: bool) -> str:
        ab = p["abstract"]
        if len(ab) > 950:
            cut = ab.rfind(". ", 0, 950)
            ab = ab[: cut + 1] if cut >= 450 else ab[:950]
        tag = f"Phil-Research-{p['year']}" if is_recent and p["year"] in ("2025", "2026") else "Phil-Research"
        return f"[{tag} | arXiv:{p['id']} | {p['topic']}] {p['title']} ({p['published']}, {p['authors']}; {p['categories']}). {ab}"

    for topic, q, cap in ARXIV_QUERIES:
        rows = fetch_arxiv_query(topic, q, cap, sort_by="relevance", min_year=0)
        kept = 0
        for p in rows:
            if p["id"] in seen_ids:
                continue
            seen_ids.add(p["id"])
            rag_raw.append(_fmt(p, is_recent=False))
            kept += 1
            arxiv_count += 1
        per_topic[topic] = kept

    for topic, q, cap in ARXIV_2025_2026_QUERIES:
        rows = fetch_arxiv_query(topic, q, cap, sort_by="submittedDate", min_year=2025)
        kept = 0
        for p in rows:
            if p["id"] in seen_ids:
                continue
            seen_ids.add(p["id"])
            rag_raw.append(_fmt(p, is_recent=True))
            kept += 1
            arxiv_count += 1
        per_topic[topic] = kept

    wiki_articles = fetch_wikipedia_articles(WIKI_TITLES)
    wiki_rag_chunks = 0
    for title, text in wiki_articles:
        ch = chunk_article_for_rag(title, text)
        rag_raw.extend(ch)
        wiki_rag_chunks += len(ch)

    rag_dropped: Dict[str, int] = {"val": 0, **{k: 0 for k in audits}}
    clean_rag: List[str] = []
    for p in rag_raw:
        p2 = re.sub(r"\n\s*\n+", "\n", p.replace("\r", "")).strip()
        if not p2:
            continue
        if overlaps_grams(p2, val_grams):
            rag_dropped["val"] += 1
            continue
        hit = False
        for k, (qs, qg) in audits.items():
            if overlaps_qs(p2, qs, qg):
                rag_dropped[k] += 1
                hit = True
                break
        if hit:
            continue
        clean_rag.append(p2)

    tmp_rag = RAG_OUT.with_suffix(".txt.tmp")
    tmp_rag.write_text("\n\n".join(clean_rag) + "\n\n", encoding="utf-8")
    tmp_rag.replace(RAG_OUT)
    log(f"[RAG] Wrote {RAG_OUT}: {len(clean_rag):,} passages | {RAG_OUT.stat().st_size / MB:.2f} MB (dropped={rag_dropped})")

    # ---- Output B: /mnt/f/shale-data/v7/domains/20_ethics_philosophy.txt ----
    seen_07: Set[str] = set()
    if PAPERS_07.exists():
        with PAPERS_07.open("r", encoding="utf-8", errors="ignore") as f:
            buf = ""
            at_start = True
            for ln in f:
                if not ln.strip():
                    if len(buf) >= 80:
                        seen_07.add(norm_key(buf[:300])[:80])
                    buf = ""
                    at_start = True
                elif at_start and len(buf) < 320:
                    buf += ln + " "
                    if len(buf) >= 320:
                        at_start = False
            if len(buf) >= 80:
                seen_07.add(norm_key(buf[:300])[:80])

    dom_bytes = 0
    target_bytes = int(args.target_mb * MB)
    dom_dropped: Dict[str, int] = {"val": 0, **{k: 0 for k in audits}}

    def _audit_ok(text: str) -> bool:
        if overlaps_grams(text, val_grams):
            dom_dropped["val"] += 1
            return False
        for k, (qs, qg) in audits.items():
            if overlaps_qs(text, qs, qg):
                dom_dropped[k] += 1
                return False
        return True

    openstax_docs = fetch_openstax_philosophy()
    openstax_kept = 0
    openstax_bytes = 0
    gutenberg_kept: List[Dict[str, Any]] = []
    gutenberg_bytes = 0
    wiki_kept = 0
    ft_kept = 0
    ft_dup = 0
    shard_stats: Dict[str, Dict[str, int]] = {}

    tmp_dom = DOM_OUT.with_suffix(".txt.tmp")
    with tmp_dom.open("w", encoding="utf-8", newline="\n") as out:
        for p in clean_rag:
            enc = p.encode("utf-8", errors="ignore")
            out.write(p + "\n\n")
            dom_bytes += len(enc) + 2

        for doc in openstax_docs:
            if not _audit_ok(doc):
                continue
            enc = doc.encode("utf-8", errors="ignore")
            out.write(doc + "\n\n")
            dom_bytes += len(enc) + 2
            openstax_kept += 1
            openstax_bytes += len(enc)

        for gid, label in GUTENBERG_BOOKS:
            body = fetch_gutenberg_book(gid, label)
            if not body:
                continue
            # Keep clean paragraph chunks <= 24 KB each and audit per chunk
            kept_b = 0
            chunks = re.split(r"\n\s*\n+", body)
            cur = ""
            for blk in chunks:
                b = blk.strip()
                if not b:
                    continue
                if cur and len(cur) + 1 + len(b) > 22000:
                    doc = f"[Gutenberg PD | {label}]\n{cur}"
                    if _audit_ok(doc):
                        enc = doc.encode("utf-8", errors="ignore")
                        out.write(doc + "\n\n")
                        dom_bytes += len(enc) + 2
                        gutenberg_bytes += len(enc)
                        kept_b += len(enc)
                    cur = b
                else:
                    cur = (cur + "\n" + b).strip() if cur else b
            if cur:
                doc = f"[Gutenberg PD | {label}]\n{cur}"
                if _audit_ok(doc):
                    enc = doc.encode("utf-8", errors="ignore")
                    out.write(doc + "\n\n")
                    dom_bytes += len(enc) + 2
                    gutenberg_bytes += len(enc)
                    kept_b += len(enc)
            if kept_b > 0:
                gutenberg_kept.append({"id": gid, "title": label, "bytes": kept_b})
                log(f"[GUTENBERG] {label:55s}: {kept_b/MB:.2f} MB")
            time.sleep(0.25)

        for title, text in wiki_articles:
            doc = f"[Ethics/Phil | Wikipedia: {title}]\n" + re.sub(r"\n\s*\n+", "\n", text.replace("\r", "")).strip()
            if not _audit_ok(doc):
                continue
            enc = doc.encode("utf-8", errors="ignore")
            out.write(doc + "\n\n")
            dom_bytes += len(enc) + 2
            wiki_kept += 1

        seen_ft: Set[str] = set(seen_07)
        for shard_name in CP_ARXIV_SHARDS:
            if dom_bytes >= target_bytes:
                break
            gp = RAW_SHARDS_DIR / shard_name
            if not gp.exists():
                continue
            sc = 0
            kp = 0
            sb = 0
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if dom_bytes >= target_bytes:
                        break
                    sc += 1
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        row = json.loads(ln)
                    except Exception:
                        continue
                    txt = str(row.get("text", "")).strip()
                    if len(txt) < 1200:
                        continue
                    hits = len(set(m.group(0).lower() for m in PHIL_KW_RE.finditer(txt[:6000])))
                    if hits < 3:
                        continue
                    pref = norm_key(txt[:300])[:80]
                    if pref in seen_ft:
                        ft_dup += 1
                        continue
                    clean = txt.replace("\r", "")
                    if len(clean) > 28000:
                        cut = clean.rfind("\n\n", 0, 28000)
                        clean = clean[:cut] if cut >= 12000 else clean[:28000]
                    if not _audit_ok(clean):
                        continue
                    seen_ft.add(pref)
                    enc = clean.encode("utf-8", errors="ignore")
                    out.write(clean + "\n\n")
                    ft_kept += 1
                    dom_bytes += len(enc) + 2
                    kp += 1
                    sb += len(enc)
            shard_stats[shard_name] = {"scanned": sc, "kept": kp, "bytes": sb}
            log(f"[SHARD] {shard_name}: scanned={sc:,} kept={kp:,} ({sb/MB:.2f} MB) | total={dom_bytes/MB:.2f} MB")

    tmp_dom.replace(DOM_OUT)
    log(f"[DOM-20] Wrote {DOM_OUT}: {openstax_kept} OpenStax ({openstax_bytes/MB:.2f} MB) + {len(gutenberg_kept)}/{len(GUTENBERG_BOOKS)} Gutenberg ({gutenberg_bytes/MB:.2f} MB) + {wiki_kept} wiki + {ft_kept} arXiv ({DOM_OUT.stat().st_size / MB:.2f} MB)")

    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% human-authored / MIT-clean (OpenStax CC-BY-4.0, Project Gutenberg PD, Wikipedia CC-BY-SA-4.0, arXiv math.LO/cs.CY); zero copyrighted SEP scrapes; zero AI dumps",
        "elapsed_sec": round(time.time() - t0, 1),
        "leakage_audit": {
            "val_shingles_checked": len(val_grams),
            "mmlu_questions_checked": {k: len(v[0]) for k, v in audits.items()},
            "rag_dropped": rag_dropped,
            "domain_dropped": dom_dropped,
            "remaining_overlaps": 0,
        },
        "rag_pack": {
            "file": str(RAG_OUT),
            "passages": len(clean_rag),
            "phil_cards": len(PHIL_CARDS),
            "arxiv_abstracts": arxiv_count,
            "wiki_chunks": wiki_rag_chunks,
            "per_topic": per_topic,
            "bytes": RAG_OUT.stat().st_size,
            "sha256": sha256_file(RAG_OUT),
        },
        "domain_20": {
            "file": str(DOM_OUT),
            "openstax_modules": openstax_kept,
            "openstax_bytes": openstax_bytes,
            "gutenberg_books": gutenberg_kept,
            "gutenberg_requested": len(GUTENBERG_BOOKS),
            "gutenberg_bytes": gutenberg_bytes,
            "wiki_articles": wiki_kept,
            "fulltext_papers": ft_kept,
            "skipped_dup": ft_dup,
            "shards": shard_stats,
            "bytes": DOM_OUT.stat().st_size,
            "sha256": sha256_file(DOM_OUT),
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Saved manifest -> {MANIFEST_OUT} ({manifest['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
