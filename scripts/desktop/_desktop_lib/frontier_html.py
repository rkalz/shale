"""Polite HTTP fetching, HTML text/link extraction, chunking, and RSS/Atom feed parsing helpers."""

from __future__ import annotations

import hashlib
import html
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

USER_AGENT = "Shale-Local-Research-RAG/1.0 (+offline-research-index; respects-gates)"
TIMEOUT_SEC = 12
MAX_CHUNK_CHARS = 850
MAX_CHUNKS_PER_ARTICLE = 8
MIN_CHUNK_CHARS = 80
REQUEST_DELAY_SEC = 0.25

_BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "li", "pre", "blockquote", "tr"}
_SKIP_TAGS = {"script", "style", "nav", "footer", "header", "svg", "noscript", "aside", "form", "button"}

_GATE_RE = re.compile(
    r"(?:cf-browser-verification|just a moment\.\.\.|verify you are human|captcha|attention required! \| cloudflare|enable javascript and cookies)",
    re.IGNORECASE,
)

_ML_FILTER_RE = re.compile(
    r"\b(?:llm|language model|transformer|moe|mixture of experts|quantiz|bitnet|1\.58|ternary|"
    r"grpo|gspo|rspo|dpo|orpo|rlvr|rlhf|sft|post-training|pretraining|pre-training|"
    r"distill|flash\s*attention|attention|kernel|triton|cuda|vulkan|rocm|wmma|gemm|simd|"
    r"speculative|kv[\s-]?cache|muon|optimizer|smol|qwen|olmo|llama|gemma|deepseek|bitdistill|"
    r"reward|honesty|honeypot|reasoning|eval|benchmark|mmlu|gsm8k|humaneval|mbpp|vlm|multimodal|"
    r"speech|asr|whisper|moonshine|rag|retrieval|bm25|tokenizer|bpe|rope|rmsnorm|scaling|fp8|bf16|fp16|int8)\b",
    re.IGNORECASE,
)

_WS_RE = re.compile(r"[ \t\f\v]+")
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_YEAR_MONTH_RE = re.compile(r"\b(20\d{2})[/\-](\d{2})(?:[/\-](\d{2}))?\b")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._buf: List[str] = []
        self.paragraphs: List[str] = []
        self.title: str = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        if self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        if self._skip_depth == 0 and t in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._in_title and not self.title:
            self.title = _WS_RE.sub(" ", data).strip()
        if self._skip_depth > 0:
            return
        if data:
            self._buf.append(data)

    def _flush(self) -> None:
        txt = _WS_RE.sub(" ", "".join(self._buf)).strip()
        txt = txt.replace("\r", " ").replace("\n", " ")
        txt = _WS_RE.sub(" ", txt).strip()
        self._buf.clear()
        if len(txt) >= 30:
            self.paragraphs.append(txt)

    def finish(self) -> Tuple[str, List[str]]:
        self._flush()
        return self.title, self.paragraphs


class _LinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: List[Tuple[str, str]] = []
        self._href: Optional[str] = None
        self._txt: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "a":
            ad = dict(attrs)
            href = ad.get("href")
            if href:
                self._href = href
                self._txt = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._txt.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            text = _WS_RE.sub(" ", "".join(self._txt)).strip()
            self.links.append((self._href, text))
            self._href = None
            self._txt = []


_HOST_LOCK = threading.Lock()
_HOST_NEXT_AT: Dict[str, float] = {}


def _wait_host_slot(url: str, delay: float = REQUEST_DELAY_SEC) -> None:
    """Thread-safe per-host rate limiter so unrelated domains fetch concurrently."""
    host = urllib.parse.urlparse(url).netloc.lower()
    if not host or delay <= 0.0:
        return
    with _HOST_LOCK:
        now = time.monotonic()
        next_t = _HOST_NEXT_AT.get(host, now)
        wait = max(0.0, next_t - now)
        _HOST_NEXT_AT[host] = max(now, next_t) + delay
    if wait > 0.0:
        time.sleep(wait)


def fetch_url(url: str) -> Tuple[Optional[str], str]:
    """Fetch URL politely. Returns (body_text, status_reason)."""
    _wait_host_slot(url, REQUEST_DELAY_SEC)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if any(bad in ctype for bad in ("image/", "video/", "audio/", "application/pdf", "application/octet-stream")):
                return None, f"non_text_ctype:{ctype}"
            raw = resp.read(2 * 1024 * 1024)
            body = raw.decode("utf-8", errors="replace").replace("\x00", "")
            if not body.strip():
                return None, "empty"
            if _GATE_RE.search(body[:4000]):
                return None, "gated_challenge"
            return body, "ok"
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 429, 503):
            return None, f"gated_http_{e.code}"
        return None, f"http_{e.code}"
    except Exception as e:
        return None, f"err:{type(e).__name__}"


def html_to_paragraphs(raw_html: str) -> Tuple[str, List[str]]:
    m_art = re.search(r"<article\b[^>]*>(.*?)</article>", raw_html, flags=re.DOTALL | re.IGNORECASE)
    if not m_art:
        m_art = re.search(r"<main\b[^>]*>(.*?)</main>", raw_html, flags=re.DOTALL | re.IGNORECASE)
    target = m_art.group(1) if m_art else raw_html
    ex = _TextExtractor()
    try:
        ex.feed(target)
    except Exception:
        pass
    title, paras = ex.finish()
    if not title:
        mt = re.search(r"<title[^>]*>(.*?)</title>", raw_html, flags=re.DOTALL | re.IGNORECASE)
        if mt:
            title = _WS_RE.sub(" ", html.unescape(re.sub(r"<[^>]+>", " ", mt.group(1)))).strip()
    return title, paras


def chunk_article(source: str, date: str, title: str, url: str, paras: List[str]) -> List[str]:
    clean_title = _WS_RE.sub(" ", html.unescape(title or "Untitled")).replace("\n", " ").strip()[:140]
    clean_date = date or "unknown"
    prefix = f"[Frontier-Blog | {source} | {clean_date} | {clean_title}] ({url}) "
    budget = max(250, MAX_CHUNK_CHARS - len(prefix))

    chunks: List[str] = []
    cur = ""
    for p in paras:
        p = _WS_RE.sub(" ", p.replace("\n", " ").replace("\r", " ")).strip()
        if len(p) < 35:
            continue
        if len(cur) + len(p) + 1 <= budget:
            cur = f"{cur} {p}".strip()
        else:
            if len(cur) >= MIN_CHUNK_CHARS:
                chunks.append(prefix + cur)
                if len(chunks) >= MAX_CHUNKS_PER_ARTICLE:
                    return chunks
            if len(p) > budget:
                pos = 0
                while pos < len(p) and len(chunks) < MAX_CHUNKS_PER_ARTICLE:
                    piece = p[pos : pos + budget]
                    if pos + budget < len(p):
                        cut = piece.rfind(". ")
                        if cut >= budget // 2:
                            piece = piece[: cut + 1]
                    piece = piece.strip()
                    if len(piece) >= MIN_CHUNK_CHARS:
                        chunks.append(prefix + piece)
                    pos += max(1, len(piece))
                cur = ""
            else:
                cur = p
    if len(cur) >= MIN_CHUNK_CHARS and len(chunks) < MAX_CHUNKS_PER_ARTICLE:
        chunks.append(prefix + cur)
    return chunks


def _extract_date(s: str) -> str:
    if not s:
        return ""
    m = _DATE_RE.search(s)
    if m:
        return m.group(1)
    m2 = re.search(r"(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(20\d{2})", s, re.I)
    if m2:
        months = {"jan": "01", "feb": "02", "mar": "03", "apr": "04", "may": "05", "jun": "06",
                  "jul": "07", "aug": "08", "sep": "09", "oct": "10", "nov": "11", "dec": "12"}
        return f"{m2.group(3)}-{months[m2.group(2)[:3].lower()]}-{int(m2.group(1)):02d}"
    m3 = _YEAR_MONTH_RE.search(s)
    if m3:
        dd = m3.group(3) or "01"
        return f"{m3.group(1)}-{m3.group(2)}-{dd}"
    return ""


def _local_tag(tag: str) -> str:
    return tag.split("}")[-1].lower()


def parse_feed(xml_text: str) -> List[Dict[str, str]]:
    """Parse RSS 2.0 or Atom feed into [{title, url, date, body_html}]."""
    items: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text.strip())
    except ET.ParseError:
        return items

    rtag = _local_tag(root.tag)
    nodes = []
    if rtag == "feed":
        nodes = [c for c in root if _local_tag(c.tag) == "entry"]
    else:
        for ch in root.iter():
            if _local_tag(ch.tag) == "item":
                nodes.append(ch)

    for node in nodes:
        title = ""
        url = ""
        date = ""
        body = ""
        for c in node:
            lt = _local_tag(c.tag)
            txt = (c.text or "").strip()
            if lt == "title" and not title:
                title = html.unescape(txt)
            elif lt == "link":
                href = c.attrib.get("href", "").strip()
                rel = c.attrib.get("rel", "alternate").lower()
                if href and (not url or rel == "alternate"):
                    url = href
                elif txt and not url:
                    url = txt
            elif lt in ("pubdate", "published", "updated", "date") and not date:
                date = _extract_date(txt)
            elif lt in ("encoded", "content") and len(txt) > len(body):
                body = txt
            elif lt in ("summary", "description") and len(txt) > len(body):
                body = txt
        if url:
            if not date:
                date = _extract_date(url)
            items.append({"title": title, "url": url, "date": date, "body_html": body})
    return items
