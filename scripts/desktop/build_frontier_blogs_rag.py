#!/usr/bin/env python3
"""Build a local-only frontier-lab & ML-systems research blog RAG pack for Shale.

POLICY:
  - LOCAL OFFLINE RAG ONLY: Never mixed into public MIT pretraining weights or redistributed.
  - POLITELY RESPECTS ACCESS GATES: Uses a plain stdlib urllib User-Agent, short timeouts,
    per-request delays, and immediately skips any 403/429/CAPTCHA/challenge page. Never bypasses.
  - Zero third-party dependencies (pure Python 3 stdlib).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.frontier_html import (  # noqa: E402, F401
    MAX_CHUNKS_PER_ARTICLE,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    REQUEST_DELAY_SEC,
    TIMEOUT_SEC,
    USER_AGENT,
    _LinkExtractor,
    _ML_FILTER_RE,
    _TextExtractor,
    _extract_date,
    _local_tag,
    _wait_host_slot,
    chunk_article,
    fetch_url,
    html_to_paragraphs,
    log,
    parse_feed,
    sha256_file,
)

OUT_PACK = Path("/mnt/f/shale-data/rag_frontier_blogs_local.txt")
OUT_MANIFEST = Path("/mnt/f/shale-data/v7/frontier_blogs_rag_manifest.json")


def parse_index_links(index_url: str, raw_html: str, path_regex: str, max_links: int) -> List[Dict[str, str]]:
    rx = re.compile(path_regex)
    ex = _LinkExtractor()
    try:
        ex.feed(raw_html)
    except Exception:
        pass
    seen: Set[str] = set()
    out: List[Dict[str, str]] = []
    for href, text in ex.links:
        full = urllib.parse.urljoin(index_url, href).split("#")[0].split("?")[0]
        parsed = urllib.parse.urlparse(full)
        if parsed.netloc != urllib.parse.urlparse(index_url).netloc:
            continue
        if not rx.search(parsed.path):
            continue
        if full in seen or full.rstrip("/") == index_url.rstrip("/"):
            continue
        seen.add(full)
        out.append({"title": text[:140], "url": full, "date": _extract_date(full), "body_html": ""})
        if len(out) >= max_links:
            break
    return out


SOURCES: List[Dict[str, Any]] = [
    {"name": "Thinking-Machines-Lab", "index": "https://thinkingmachines.ai/blog/", "path_re": r"^/blog/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "HuggingFace-Blog", "feed": "https://huggingface.co/blog/feed.xml", "max_posts": 30, "filter_ml": True, "fetch_article": True},
    {"name": "Qwen-Blog", "feed": "https://qwenlm.github.io/blog/index.xml", "index": "https://qwenlm.github.io/blog/", "path_re": r"^/blog/[^/]+/?$", "max_posts": 30, "filter_ml": False},
    {"name": "EleutherAI-Blog", "feed": "https://blog.eleuther.ai/index.xml", "max_posts": 30, "filter_ml": False},
    {"name": "Stanford-Hazy-Research", "feed": "https://hazyresearch.stanford.edu/blog/feed.xml", "index": "https://hazyresearch.stanford.edu/blog/", "path_re": r"^/blog/20\d{2}-", "max_posts": 30, "filter_ml": False},
    {"name": "UC-Berkeley-BAIR", "feed": "https://bair.berkeley.edu/blog/feed.xml", "max_posts": 35, "filter_ml": True, "fetch_article": False},
    {"name": "Keller-Jordan", "feed": "https://kellerjordan.github.io/feed.xml", "index": "https://kellerjordan.github.io/", "path_re": r"^/posts/[^/]+/?$", "max_posts": 20, "filter_ml": False},
    {"name": "Lilian-Weng", "feed": "https://lilianweng.github.io/index.xml", "max_posts": 35, "filter_ml": True, "fetch_article": False},
    {"name": "Andrej-Karpathy", "feed": "https://karpathy.github.io/feed.xml", "index": "https://karpathy.github.io/", "path_re": r"^/20\d{2}/\d{2}/\d{2}/", "max_posts": 20, "filter_ml": False},
    {"name": "Simon-Boehm", "feed": "https://siboehm.com/feed.xml", "index": "https://siboehm.com/articles/", "path_re": r"^/articles/\d+/", "max_posts": 20, "filter_ml": False},
    {"name": "PyTorch-Blog", "feed": "https://pytorch.org/blog/feed/", "max_posts": 25, "filter_ml": True, "fetch_article": False},
    {"name": "AI2-AllenAI", "feed": "https://allenai.org/blog/rss.xml", "index": "https://allenai.org/blog", "path_re": r"^/blog/[^/]+", "max_posts": 20, "filter_ml": True},
    {"name": "Anthropic-Research", "index": "https://www.anthropic.com/research", "path_re": r"^/research/[^/]+", "max_posts": 20, "filter_ml": False},
    {"name": "Google-Research", "feed": "https://research.google/blog/rss/", "max_posts": 30, "filter_ml": True, "fetch_article": True},
    {"name": "DeepMind-Blog", "feed": "https://deepmind.google/blog/rss.xml", "max_posts": 30, "filter_ml": True, "fetch_article": True},
    {"name": "Mistral-AI", "index": "https://mistral.ai/news/", "path_re": r"^/news/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Meta-Engineering-ML", "feed": "https://engineering.fb.com/category/ml-applications/feed/", "max_posts": 30, "filter_ml": True, "fetch_article": True},
    {"name": "Meta-AI-Blog", "index": "https://ai.meta.com/blog/", "path_re": r"^/blog/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "OpenAI-News", "feed": "https://openai.com/news/rss.xml", "max_posts": 20, "filter_ml": True, "fetch_article": False},
    {"name": "Horace-He", "feed": "https://horace.io/feed.xml", "index": "https://horace.io/", "path_re": r"^/brrr|^/[^/]+/$", "max_posts": 20, "filter_ml": False},
    {"name": "Chris-Olah", "feed": "https://colah.github.io/rss.xml", "index": "https://colah.github.io/", "path_re": r"^/posts/", "max_posts": 20, "filter_ml": False},
    {"name": "Tim-Dettmers", "feed": "https://timdettmers.com/feed/", "max_posts": 25, "filter_ml": False, "fetch_article": True},
    {"name": "Nathan-Lambert-Interconnects", "feed": "https://www.interconnects.ai/feed", "max_posts": 30, "filter_ml": True, "fetch_article": False},
    {"name": "Sebastian-Raschka", "feed": "https://magazine.sebastianraschka.com/feed", "max_posts": 30, "filter_ml": True, "fetch_article": False},
    {"name": "Sander-Dieleman", "feed": "https://sander.ai/feed.xml", "max_posts": 20, "filter_ml": False, "fetch_article": True},
    {"name": "Edward-Yang-PyTorch", "feed": "https://blog.ezyang.com/feed/", "max_posts": 20, "filter_ml": True, "fetch_article": True},
    {"name": "Chip-Huyen", "feed": "https://huyenchip.com/feed.xml", "max_posts": 20, "filter_ml": True, "fetch_article": True},
    {"name": "Jay-Alammar", "feed": "https://jalammar.github.io/feed.xml", "max_posts": 20, "filter_ml": False, "fetch_article": True},
    {"name": "Maxime-Labonne", "feed": "https://mlabonne.github.io/blog/index.xml", "max_posts": 25, "filter_ml": True, "fetch_article": True},
    {"name": "xAI-News", "index": "https://x.ai/news", "path_re": r"^/news/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "xAI-Blog", "index": "https://x.ai/blog", "path_re": r"^/blog/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Greg-Yang", "feed": "https://thegregyang.com/feed.xml", "index": "https://thegregyang.com/", "path_re": r"^/(?:blog|posts|post)/[^/]+", "max_posts": 20, "filter_ml": False},
    {"name": "Jason-Wei", "index": "https://www.jasonwei.net/blog", "path_re": r"^/blog/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Yi-Tay", "index": "https://www.yitay.net/blog", "path_re": r"^/blog/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "DeepSeek-News", "index": "https://api-docs.deepseek.com/news", "path_re": r"^/news/news", "max_posts": 25, "filter_ml": False},
    {"name": "Z-ai-GLM-Blog", "index": "https://z.ai/blog", "path_re": r"^/blog/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Moonshot-Kimi", "index": "https://moonshotai.github.io/", "path_re": r"^/[^/]+/", "max_posts": 20, "filter_ml": False},
    {"name": "ByteDance-Seed", "index": "https://seed.bytedance.com/en/blog", "path_re": r"^/en/blog/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "MiniMax-News", "index": "https://www.minimax.io/news", "path_re": r"^/news/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Amazon-Science", "feed": "https://www.amazon.science/index.rss", "max_posts": 25, "filter_ml": True, "fetch_article": True},
    {"name": "Microsoft-Research", "feed": "https://www.microsoft.com/en-us/research/feed/", "max_posts": 30, "filter_ml": True, "fetch_article": True},
    {"name": "NVIDIA-Dev-Blog", "feed": "https://developer.nvidia.com/blog/feed", "max_posts": 30, "filter_ml": True, "fetch_article": True},
    {"name": "AMD-ROCm-Blog", "feed": "https://rocm.blogs.amd.com/blog/atom.xml", "index": "https://rocm.blogs.amd.com/", "path_re": r"^/[^/]+/[^/]+/", "max_posts": 30, "filter_ml": True, "fetch_article": True},
    {"name": "AMD-GPUOpen", "feed": "https://gpuopen.com/feed/", "max_posts": 20, "filter_ml": False, "fetch_article": True},
    {"name": "Will-DePue", "feed": "https://willdepue.substack.com/feed", "index": "https://willdepue.com/", "path_re": r"^/(?:blog|posts|writing)/[^/]+", "max_posts": 25, "filter_ml": False},
    {"name": "Unemployment-Labs", "index": "https://unemploymentlabs.com/", "path_re": r"^/[^/]+/?$", "max_posts": 20, "filter_ml": False},
    {"name": "Neel-Nanda", "feed": "https://www.neelnanda.io/blog?format=rss", "max_posts": 25, "filter_ml": False, "fetch_article": True},
    {"name": "Lucas-Beyer", "index": "https://lucasb.eyer.be/", "path_re": r"^/articles/[^/]+", "max_posts": 25, "filter_ml": False},
    {"name": "Jeremy-Bernstein", "index": "https://jeremybernste.in/", "path_re": r"^/writing/[^/]+", "max_posts": 20, "filter_ml": False},
    {"name": "Alex-Irpan", "feed": "https://www.alexirpan.com/feed.xml", "index": "https://www.alexirpan.com/", "path_re": r"^/20\d{2}/", "max_posts": 20, "filter_ml": True},
    {"name": "Eric-Jang", "feed": "https://blog.evjang.com/feeds/posts/default", "max_posts": 20, "filter_ml": True, "fetch_article": False},
    {"name": "Hamel-Husain", "feed": "https://hamel.dev/index.xml", "max_posts": 20, "filter_ml": True, "fetch_article": True},
    {"name": "Alex-Imas", "feed": "https://aleximas.substack.com/feed", "index": "https://aleximas.substack.com/", "path_re": r"^/p/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Ethan-Mollick", "feed": "https://www.oneusefulthing.org/feed", "index": "https://www.oneusefulthing.org/", "path_re": r"^/p/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Eric-Topol-GroundTruths", "feed": "https://erictopol.substack.com/feed", "index": "https://erictopol.substack.com/", "path_re": r"^/p/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Terence-Tao", "feed": "https://terrytao.wordpress.com/feed/", "max_posts": 20, "filter_ml": False},
    {"name": "Simon-Willison", "feed": "https://simonwillison.net/atom/entries/", "max_posts": 30, "filter_ml": True, "fetch_article": False},
    {"name": "Eugene-Yan", "feed": "https://eugeneyan.com/rss/", "max_posts": 25, "filter_ml": True, "fetch_article": True},
    {"name": "Embrace-The-Red", "feed": "https://embracethered.com/blog/rss.xml", "index": "https://embracethered.com/blog/", "path_re": r"^/blog/posts/\d{4}/", "max_posts": 25, "filter_ml": False},
    {"name": "METR-Blog", "feed": "https://metr.org/blog/rss.xml", "index": "https://metr.org/blog/", "path_re": r"^/blog/\d{4}-", "max_posts": 25, "filter_ml": False},
    {"name": "Epoch-AI", "feed": "https://epochai.substack.com/feed", "index": "https://epoch.ai/blog", "path_re": r"^/(?:blog|data-insights)/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Stanford-RegLab", "feed": "https://reglab.stanford.edu/feed/", "index": "https://reglab.stanford.edu/publications/", "path_re": r"^/publications/[^/]+/?$", "max_posts": 20, "filter_ml": False},
    {"name": "Brian-Potter-ConstructionPhysics", "feed": "https://www.construction-physics.com/feed", "index": "https://www.construction-physics.com/", "path_re": r"^/p/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Jeff-Asher-Jeffalytics", "feed": "https://jasher.substack.com/feed", "index": "https://jasher.substack.com/", "path_re": r"^/p/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Fabian-Giesen-ryg", "feed": "https://fgiesen.wordpress.com/feed/", "max_posts": 25, "filter_ml": False},
    {"name": "Casey-Muratori-ComputerEnhance", "feed": "https://www.computerenhance.com/feed", "index": "https://www.computerenhance.com/", "path_re": r"^/p/[^/]+/?$", "max_posts": 25, "filter_ml": False},
    {"name": "Stefan-Reinalter-Molecular", "feed": "https://blog.molecular-matters.com/feed/", "max_posts": 25, "filter_ml": False},
    {"name": "Arseny-Kapoulkine-zeux", "feed": "https://zeux.io/feed.xml", "max_posts": 25, "filter_ml": False},
    {"name": "Bruce-Dawson-RandomASCII", "feed": "https://randomascii.wordpress.com/feed/", "max_posts": 25, "filter_ml": False},
    {"name": "Rodrigo-Copetti-Consoles", "feed": "https://www.copetti.org/index.xml", "index": "https://www.copetti.org/writings/consoles/", "path_re": r"^/writings/consoles/[^/]+/?$", "max_posts": 25, "filter_ml": False},
]


def harvest_source(cfg: Dict[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    name = cfg["name"]
    max_posts = int(cfg.get("max_posts", 25))
    filter_ml = bool(cfg.get("filter_ml", False))
    fetch_article = bool(cfg.get("fetch_article", True))

    entries: List[Dict[str, str]] = []
    mode = ""
    last_status = "none"

    if cfg.get("feed"):
        body, status = fetch_url(cfg["feed"])
        last_status = status
        if body:
            parsed = parse_feed(body)
            if parsed:
                entries = parsed
                mode = "feed"
            else:
                last_status = "feed_empty_or_invalid"
        else:
            log(f"  [SKIP-FEED] {name}: {cfg['feed']} ({status})")

    if not entries and cfg.get("index"):
        body, status = fetch_url(cfg["index"])
        last_status = status
        if body:
            entries = parse_index_links(cfg["index"], body, cfg["path_re"], max_posts * 2)
            mode = "index"
        else:
            log(f"  [SKIP-GATED] {name}: {cfg['index']} ({status})")

    if not entries:
        return [], {"source": name, "status": last_status, "mode": mode, "articles": 0, "passages": 0}

    passages: List[str] = []
    articles_ok = 0
    articles_skipped = 0
    for ent in entries:
        if articles_ok >= max_posts:
            break
        title = ent.get("title", "")
        url = ent.get("url", "")
        date = ent.get("date", "")
        body_html = ent.get("body_html", "")

        if filter_ml and not _ML_FILTER_RE.search(f"{title} {body_html[:600]}"):
            continue

        paras: List[str] = []
        if body_html:
            ftitle, paras = html_to_paragraphs(body_html)
            if not title and ftitle:
                title = ftitle
        total_len = sum(len(x) for x in paras)

        if (total_len < 300 and fetch_article) or (mode == "index"):
            art_html, status = fetch_url(url)
            if art_html:
                atitle, aparas = html_to_paragraphs(art_html)
                if sum(len(x) for x in aparas) > total_len:
                    paras = aparas
                if atitle and (not title or len(title) < 6):
                    title = atitle
                if not date:
                    date = _extract_date(art_html[:6000])
            elif total_len < 120:
                articles_skipped += 1
                continue

        if sum(len(x) for x in paras) < 120:
            articles_skipped += 1
            continue

        chs = chunk_article(name, date, title, url, paras)
        if chs:
            passages.extend(chs)
            articles_ok += 1

    log(f"  [OK] {name} ({mode}): {articles_ok} articles -> {len(passages)} passages (skipped={articles_skipped})")
    return passages, {
        "source": name,
        "status": "ok" if articles_ok > 0 else f"no_usable_articles({last_status})",
        "mode": mode,
        "articles": articles_ok,
        "articles_skipped": articles_skipped,
        "passages": len(passages),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build local-only frontier-lab & ML-systems research blog RAG pack.")
    ap.add_argument("--workers", type=int, default=6, help="Concurrent worker threads across distinct hosts (default: 6)")
    args = ap.parse_args()

    t0 = time.time()
    all_passages: List[str] = []
    seen_hashes: Set[str] = set()
    source_stats: List[Dict[str, Any]] = []

    workers = max(1, min(args.workers, len(SOURCES)))
    log(f"[START] Harvesting {len(SOURCES)} frontier-lab & ML-systems research blogs (workers={workers}, local RAG only)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(harvest_source, SOURCES))
    for ps, st in results:
        dedup_n = 0
        for p in ps:
            p_clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", p.replace("\r", ""))
            p_clean = re.sub(r"\n{2,}", "\n", p_clean).strip()
            if len(p_clean) < MIN_CHUNK_CHARS:
                continue
            h = hashlib.sha1(p_clean[:240].lower().encode("utf-8", errors="ignore")).hexdigest()
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            all_passages.append(p_clean)
            dedup_n += 1
        st["passages_dedup"] = dedup_n
        source_stats.append(st)

    OUT_PACK.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PACK.with_suffix(".txt.tmp")
    body = "\n\n".join(all_passages) + ("\n\n" if all_passages else "")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(OUT_PACK)

    sz = OUT_PACK.stat().st_size
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "LOCAL OFFLINE RAG ONLY — never mixed into public MIT pretraining weights; respects HTTP/anti-bot gates",
        "pack_path": str(OUT_PACK),
        "passages": len(all_passages),
        "bytes": sz,
        "sha256": sha256_file(OUT_PACK),
        "elapsed_sec": round(time.time() - t0, 1),
        "sources": source_stats,
    }
    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"[DONE] Wrote {OUT_PACK}: {len(all_passages):,} passages | {sz / (1024 * 1024):.2f} MB in {manifest['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
