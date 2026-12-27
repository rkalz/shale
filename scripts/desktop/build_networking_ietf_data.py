#!/usr/bin/env python3
"""Build human-authored Networking, IETF RFCs & Wired/Wireless Standards
RAG pack + modular v7 corpus shard.

Strict MIT-clean licensing split:
  - Output A (RAG): /mnt/f/shale-data/rag_ietf_rfcs.txt
      1. 10 curated networking & wired/wireless conceptual cards
      2. 37 fundamental verbatim IETF RFCs fetched directly from rfc-editor.org
         (header/form-feed stripped, capped cleanly per RFC for sharp BM25)
      3. Official arXiv API (cs.NI & eess.SP + 2025-26)
      4. Official Wikipedia Action API (CC-BY-SA 4.0, exlimit=1) ~28 deep articles
  - Output B (Weights): /mnt/f/shale-data/v7/domains/19_networking_protocols.txt (180 MB cap)
      *NO verbatim IETF RFC prose in weights!* Strictly CC-BY/CC-BY-SA/open-literature:
      1. Peterson & Davie (SystemsApproach/book, CC-BY 4.0) & Bonaventure (obonaventure/cnp3, CC-BY-SA 3.0)
      2. Curated conceptual cards + arXiv abstracts + full Wikipedia deep articles
      3. Full-text cs.NI / eess.SP papers from cached Common Pile shards
  - Zero overlap with val_v7_balanced.txt, mmlu_college_cs.jsonl,
    mmlu_electrical_engineering.jsonl, or mmlu_computer_security.jsonl.
  - Manifest: /mnt/f/shale-data/v7/networking_ietf_manifest.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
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
RAG_OUT = DATA_DIR / "rag_ietf_rfcs.txt"
DOM_OUT = DOM_DIR / "19_networking_protocols.txt"
VAL_TXT = V7_DIR / "val_v7_balanced.txt"
MMLU_CS_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_college_cs.jsonl"
MMLU_EE_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_electrical_engineering.jsonl"
MMLU_SEC_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_computer_security.jsonl"
PAPERS_07 = DOM_DIR / "07_papers.txt"
MANIFEST_OUT = V7_DIR / "networking_ietf_manifest.json"

MB = 1024 * 1024
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")

NET_CARDS: List[str] = [
    "[Networking | OSI & TCP/IP Layering] L1 Physical (bits, modulation, coax/fiber/RF), L2 Data Link (frames, MAC, Ethernet 802.3, Wi-Fi 802.11, ARP/NDP, VLAN 802.1Q), L3 Network (packets, IPv4/IPv6, ICMP, OSPF/BGP routing), L4 Transport (segments/datagrams, TCP, UDP, QUIC, SCTP, ports, congestion control), L7 Application (HTTP/1.1/2/3, DNS, TLS, SSH, SMTP, CoAP, MQTT). Encapsulation wraps headers downward; MTU (typically 1500B Ethernet) governs fragmentation or PMTUD.",
    "[Networking | TCP State Machine & Congestion Control] 3-way handshake (SYN -> SYN-ACK -> ACK), teardown (FIN/ACK + TIME_WAIT 2*MSL). Reliability via sequence/ack numbers, SACK, cumulative ACKs, and retransmission timeout (RTO = SRTT + 4*RTTVAR). Congestion control: slow start (exponential), congestion avoidance (AIMD), fast retransmit/recovery (CUBIC, BBR pacing via bottleneck BW & min-RTT estimates). Flow control via advertised rwnd.",
    "[Networking | QUIC & HTTP/3 (RFC 9000/9114)] QUIC runs over UDP with always-on TLS 1.3 integrated directly into the transport handshake (1-RTT fresh, 0-RTT resumed). Eliminates TCP head-of-line blocking by multiplexing independent streams; supports connection migration across NAT rebinding/Wi-Fi-to-cellular via Connection IDs (CID). HTTP/3 replaces HPACK with QPACK header compression over QUIC streams.",
    "[Networking | IPv6, SLAAC, NDP & 6LoWPAN] IPv6 uses 128-bit addresses (zero-compressed hex), fixed 40-byte header (no in-network fragmentation), mandatory extension-header chain, and Neighbor Discovery Protocol (ICMPv6 RS/RA/NS/NA replacing ARP). SLAAC autoconfigures addresses from RA prefix + IID. 6LoWPAN (RFC 4944/6282) compresses IPv6+UDP headers to fit 127-byte IEEE 802.15.4 IoT frames.",
    "[Networking | Routing: OSPF (IGP) vs. BGP-4 (EGP)] OSPF (RFC 2328/5340) is a link-state intra-domain protocol using flooded LSAs and Dijkstra shortest-path first (SPF) across hierarchical areas (Area 0 backbone). BGP-4 (RFC 4271) is a path-vector inter-domain protocol over TCP port 179 exchanging AS_PATH prefixes; best-path selection checks LOCAL_PREF -> shortest AS_PATH -> ORIGIN -> MED -> eBGP over iBGP -> lowest IGP cost -> router ID.",
    "[Networking | DNS & DNS-over-HTTPS (RFC 1034/1035/8484)] Hierarchical distributed database mapping names to records (A, AAAA, CNAME, MX, NS, TXT, SRV, PTR, CAA). Recursive resolvers query Root -> TLD -> Authoritative servers; UDP port 53 (<=512B classic, EDNS0 larger), TCP fallback for truncation/zone transfer. DoH (RFC 8484) and DoT (port 853) encrypt DNS queries; DNSSEC cryptographically signs RRsets.",
    "[Networking | Wired Ethernet (802.3) Concepts] Modern Ethernet is full-duplex switched point-to-point fiber/twisted-pair (1GBASE-T to 400GBASE-DR4) with 64-1500B payload (9000B jumbo), 14B header + 4B CRC32 FCS. PAM-3/PAM-4/PAM-16 signaling & FEC (RS-FEC on 25G/100G/400G). L2 switches learn source MACs into CAM tables and prevent loops via RSTP/MSTP or EVPN/VXLAN overlays.",
    "[Networking | Wireless Wi-Fi (802.11) PHY & MAC Concepts] Half-duplex shared RF spectrum using CSMA/CA with random backoff, NAV virtual carrier sense, and optional RTS/CTS for hidden nodes. PHY evolved from DSSS/CCK -> OFDM (802.11a/g/n/ac) -> OFDMA + MU-MIMO + 1024-QAM/4096-QAM + BSS coloring (Wi-Fi 6/6E/7, 2.4/5/6 GHz). Security moved from broken WEP/WPA-TKIP to WPA2-CCMP (AES-CCM) and WPA3-SAE (Dragonfly password-authenticated key exchange).",
    "[Networking | Cellular & Signal Theory Basics (OFDM / MIMO / Shannon)] Shannon-Hartley capacity C = B * log2(1 + S/N) bounds error-free bit rate given bandwidth B and SNR. Multipath fading causes inter-symbol interference (ISI); OFDM splits wideband channels into orthogonal narrowband subcarriers with a cyclic prefix. MIMO uses spatial diversity/multiplexing across multiple antennas; LDPC/Polar codes approach Shannon limits.",
    "[Networking | Wireless/IoT IETF Protocols] RPL (RFC 6550) builds Destination-Oriented Directed Acyclic Graphs (DODAGs) for low-power lossy mesh networks (LLNs). CoAP (RFC 7252) provides RESTful UDP messaging with compact 4-byte headers (DTLS-secured). EAP-TLS (RFC 5216) handles mutual X.509 authentication on Wi-Fi 802.1X enterprise networks.",
]

RFC_LIST: List[Tuple[int, str]] = [
    (768, "UDP"), (791, "IPv4"), (792, "ICMPv4"), (826, "ARP"),
    (1034, "DNS-Concepts"), (1035, "DNS-Spec"), (2119, "KeyWords"), (2131, "DHCPv4"),
    (2328, "OSPFv2"), (3339, "Timestamps"), (3986, "URI"), (4251, "SSH-Arch"),
    (4253, "SSH-Transport"), (4271, "BGP-4"), (4443, "ICMPv6"), (4861, "IPv6-NDP"),
    (4944, "6LoWPAN"), (5216, "EAP-TLS"), (5321, "SMTP"), (5905, "NTPv4"),
    (6455, "WebSocket"), (6550, "RPL"), (6749, "OAuth2"), (7252, "CoAP"),
    (7519, "JWT"), (8200, "IPv6"), (8259, "JSON"), (8439, "ChaCha20-Poly1305"),
    (8446, "TLS-1.3"), (8484, "DoH"), (9000, "QUIC"), (9110, "HTTP-Semantics"),
    (9112, "HTTP-1.1"), (9114, "HTTP-3"), (9180, "HPKE"), (9293, "TCP"),
    (9669, "eBPF-ISA"),
]

BOOK_REPOS: List[Tuple[str, str, str, Tuple[str, ...], int]] = [
    ("SystemsApproach/book", "https://github.com/SystemsApproach/book/archive/refs/heads/master.tar.gz", "CC-BY-4.0", (".rst", ".md"), 15),
    ("obonaventure/cnp3", "https://github.com/obonaventure/cnp3/archive/refs/heads/master.tar.gz", "CC-BY-SA-3.0", (".rst", ".md"), 15),
]

WIKI_TITLES: List[str] = [
    "Internet protocol suite", "Transmission Control Protocol", "User Datagram Protocol",
    "QUIC", "IPv4", "IPv6", "Border Gateway Protocol", "Open Shortest Path First",
    "Domain Name System", "HTTP", "HTTP/3", "Transport Layer Security", "Secure Shell",
    "Ethernet", "IEEE 802.11", "Wi-Fi 6", "OFDM", "MIMO", "CSMA/CA",
    "Shannon–Hartley theorem", "TCP congestion control", "Neighbor Discovery Protocol",
    "Dynamic Host Configuration Protocol", "Network Time Protocol", "WebSocket",
    "6LoWPAN", "Constrained Application Protocol", "IEEE 802.1X",
]

ARXIV_QUERIES: List[Tuple[str, str, int]] = [
    ("cs.NI-Transport-Routing", 'cat:cs.NI AND ("QUIC" OR "TCP" OR "congestion control" OR "BGP" OR "BBR" OR "HTTP/3" OR "RDMA")', 150),
    ("cs.NI-Wireless-MAC", 'cat:cs.NI AND ("Wi-Fi" OR "802.11" OR "OFDMA" OR "wireless" OR "6LoWPAN" OR "5G" OR "cellular")', 140),
    ("eess.SP-PHY-OFDM-MIMO", 'cat:eess.SP AND ("OFDM" OR "MIMO" OR "channel coding" OR "LDPC" OR "beamforming" OR "modulation")', 130),
]

ARXIV_2025_2026_QUERIES: List[Tuple[str, str, int]] = [
    ("Net-Wireless-2025-26", '(cat:cs.NI OR cat:eess.SP) AND ("QUIC" OR "Wi-Fi 7" OR "OFDMA" OR "MIMO" OR "congestion control" OR "6G")', 120),
]

NET_KW_RE = re.compile(
    r"\b("
    r"tcp|udp|quic|http/3|ipv6|bgp|ospf|dns|tls 1\.3|websocket|coap|6lowpan|"
    r"congestion control|bbr|cubic|ethernet|802\.11|802\.3|wi-fi|ofdm|ofdma|"
    r"mimo|beamforming|csma/ca|ldpc|shannon|packet loss|round-trip time|rtt|"
    r"routing protocol|autonomous system|link-state|path-vector|multipath fading"
    r")\b",
    re.IGNORECASE,
)

CP_ARXIV_SHARDS = [
    "arxiv-papers-0001.json.gz",
    "arxiv-papers-0002.json.gz",
    "arxiv-papers-0003.json.gz",
    "arxiv-papers-0005.json.gz",
]

RFC_FOOTER_RE = re.compile(r"^\s*[\w .,'\-]+\[Page \d+\]\s*$")
RFC_HEADER_RE = re.compile(r"^\s*RFC \d+\s+.*?(19|20)\d{2}\s*$")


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


def fetch_ietf_rfc_passages(num: int, label: str, max_chars: int = 900, max_chunks: int = 40) -> List[str]:
    url = f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ShaleLLMResearch/1.0 (https://github.com/rkalz/shale; local RAG lookup)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        log(f"  [WARN] RFC {num} ({label}) fetch failed: {e}")
        return []

    raw = raw.replace("\r", "").replace("\f", "\n")
    lines: List[str] = []
    for ln in raw.split("\n"):
        if RFC_FOOTER_RE.match(ln) or RFC_HEADER_RE.match(ln):
            continue
        lines.append(ln)
    cleaned = "\n".join(lines)

    # Split into blank-line paragraphs; drop TOC dots and short boilerplate
    paras: List[str] = []
    for blk in re.split(r"\n\s*\n+", cleaned):
        s = WS_RE.sub(" ", blk).strip()
        if len(s) < 60:
            continue
        if s.count("....") >= 2 or s.count(". . .") >= 2:
            continue
        if "Table of Contents" in s or "Status of This Memo" in s:
            continue
        if "Copyright Notice" in s or "Intellectual Property" in s:
            continue
        paras.append(s)

    chunks: List[str] = []
    cur = ""
    for p in paras:
        if len(p) > max_chars:
            p = p[:max_chars]
        if cur and len(cur) + 1 + len(p) > max_chars:
            chunks.append(f"[IETF RFC {num} | {label}] {cur}")
            cur = p
            if len(chunks) >= max_chunks:
                break
        else:
            cur = (cur + " " + p).strip() if cur else p
    if cur and len(chunks) < max_chunks:
        chunks.append(f"[IETF RFC {num} | {label}] {cur}")
    return chunks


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
            chunks.append(f"[Networking | Wiki: {title}] {cur}")
            cur = p
            if len(chunks) >= max_chunks:
                break
        else:
            cur = (cur + " " + p).strip() if cur else p
    if cur and len(chunks) < max_chunks:
        chunks.append(f"[Networking | Wiki: {title}] {cur}")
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
        req = urllib.request.Request(url, headers={"User-Agent": "shale-net-ietf-rag/1.0"})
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
    log(f"[ARXIV-NET] {topic:24s}: fetched {len(results):,} papers (sort={sort_by}, min_year={min_year})")
    return results


def fetch_book_repo_docs(repo: str, url: str, lic: str, exts: Tuple[str, ...], max_mb: int) -> Tuple[List[str], Dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "shale-net-books/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except Exception as e:
        log(f"  [WARN] Book repo {repo} download failed (graceful skip): {e}")
        return [], {"repo": repo, "license": lic, "files": 0, "bytes": 0, "error": str(e)}

    docs: List[str] = []
    tot_b = 0
    cap_b = max_mb * MB
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            members = sorted((m for m in tf.getmembers() if m.isfile()), key=lambda m: m.name)
            for m in members:
                if tot_b >= cap_b:
                    break
                if m.size < 200 or m.size > 300_000:
                    continue
                if not any(m.name.endswith(ex) for ex in exts):
                    continue
                f = tf.extractfile(m)
                if not f:
                    continue
                txt = f.read().decode("utf-8", errors="ignore").replace("\r", "")
                rel = m.name.split("/", 1)[-1]
                clean = re.sub(r"\n\s*\n+", "\n", txt).strip()
                if len(clean) < 150:
                    continue
                doc = f"[Textbook | {repo} ({lic}) | {rel}]\n{clean}"
                docs.append(doc)
                tot_b += len(doc.encode("utf-8", errors="ignore"))
    except Exception as e:
        log(f"  [WARN] Book repo {repo} parse error: {e}")
        return [], {"repo": repo, "license": lic, "files": 0, "bytes": 0, "error": str(e)}

    log(f"[BOOK-REPO] {repo:28s} ({lic:12s}): {len(docs):4,} files | {tot_b/MB:.2f} MB")
    return docs, {"repo": repo, "license": lic, "files": len(docs), "bytes": tot_b}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=180.0, help="Target MB cap for 19_networking_protocols.txt")
    args = ap.parse_args()

    t0 = time.time()
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    val_grams = build_16grams(VAL_TXT.read_text(encoding="utf-8", errors="ignore"), step=4) if VAL_TXT.exists() else set()
    audits = {
        "cs": load_eval_audit(MMLU_CS_JSONL),
        "ee": load_eval_audit(MMLU_EE_JSONL),
        "sec": load_eval_audit(MMLU_SEC_JSONL),
    }
    log(f"[AUDIT] val_shingles={len(val_grams):,} | cs={len(audits['cs'][0])} ee={len(audits['ee'][0])} sec={len(audits['sec'][0])}")

    # ---- Output A: /mnt/f/shale-data/rag_ietf_rfcs.txt ----
    non_rfc_rag: List[str] = list(NET_CARDS)
    seen_ids: Set[str] = set()
    per_topic: Dict[str, int] = {}
    arxiv_count = 0

    def _fmt(p: Dict[str, str], is_recent: bool) -> str:
        ab = p["abstract"]
        if len(ab) > 950:
            cut = ab.rfind(". ", 0, 950)
            ab = ab[: cut + 1] if cut >= 450 else ab[:950]
        tag = f"Net-Research-{p['year']}" if is_recent and p["year"] in ("2025", "2026") else "Net-Research"
        return f"[{tag} | arXiv:{p['id']} | {p['topic']}] {p['title']} ({p['published']}, {p['authors']}; {p['categories']}). {ab}"

    for topic, q, cap in ARXIV_QUERIES:
        rows = fetch_arxiv_query(topic, q, cap, sort_by="relevance", min_year=0)
        kept = 0
        for p in rows:
            if p["id"] in seen_ids:
                continue
            seen_ids.add(p["id"])
            non_rfc_rag.append(_fmt(p, is_recent=False))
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
            non_rfc_rag.append(_fmt(p, is_recent=True))
            kept += 1
            arxiv_count += 1
        per_topic[topic] = kept

    wiki_articles = fetch_wikipedia_articles(WIKI_TITLES)
    wiki_rag_chunks = 0
    for title, text in wiki_articles:
        ch = chunk_article_for_rag(title, text)
        non_rfc_rag.extend(ch)
        wiki_rag_chunks += len(ch)

    # Fetch verbatim IETF RFCs strictly for RAG (NOT for weights!)
    rfc_chunks: List[str] = []
    rfcs_fetched = 0
    rfc_per_doc: Dict[str, int] = {}
    for num, label in RFC_LIST:
        ch = fetch_ietf_rfc_passages(num, label, max_chars=900, max_chunks=40)
        if ch:
            rfcs_fetched += 1
            rfc_per_doc[f"RFC{num}"] = len(ch)
            rfc_chunks.extend(ch)
        time.sleep(0.12)
    log(f"[IETF] Fetched {rfcs_fetched}/{len(RFC_LIST)} RFCs -> {len(rfc_chunks):,} RAG passages")

    def _audit_list(items: List[str], drop_counter: Dict[str, int]) -> List[str]:
        out_items: List[str] = []
        for p in items:
            p2 = re.sub(r"\n\s*\n+", "\n", p.replace("\r", "")).strip()
            if not p2:
                continue
            if overlaps_grams(p2, val_grams):
                drop_counter["val"] += 1
                continue
            hit = False
            for k, (qs, qg) in audits.items():
                if overlaps_qs(p2, qs, qg):
                    drop_counter[k] += 1
                    hit = True
                    break
            if hit:
                continue
            out_items.append(p2)
        return out_items

    rag_dropped = {"val": 0, "cs": 0, "ee": 0, "sec": 0}
    clean_non_rfc_rag = _audit_list(non_rfc_rag, rag_dropped)
    clean_rfc_chunks = _audit_list(rfc_chunks, rag_dropped)
    clean_rag = clean_non_rfc_rag + clean_rfc_chunks

    tmp_rag = RAG_OUT.with_suffix(".txt.tmp")
    tmp_rag.write_text("\n\n".join(clean_rag) + "\n\n", encoding="utf-8")
    tmp_rag.replace(RAG_OUT)
    log(f"[RAG] Wrote {RAG_OUT}: {len(clean_rag):,} passages | {RAG_OUT.stat().st_size / MB:.2f} MB (dropped={rag_dropped})")

    # ---- Output B: /mnt/f/shale-data/v7/domains/19_networking_protocols.txt (NO verbatim RFC prose) ----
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
    dom_dropped = {"val": 0, "cs": 0, "ee": 0, "sec": 0}
    book_stats: List[Dict[str, Any]] = []
    book_files = 0
    book_bytes = 0
    wiki_kept = 0
    ft_kept = 0
    ft_dup = 0
    shard_stats: Dict[str, Dict[str, int]] = {}

    def _audit_ok(text: str) -> bool:
        if overlaps_grams(text, val_grams):
            dom_dropped["val"] += 1
            return False
        for k, (qs, qg) in audits.items():
            if overlaps_qs(text, qs, qg):
                dom_dropped[k] += 1
                return False
        return True

    tmp_dom = DOM_OUT.with_suffix(".txt.tmp")
    with tmp_dom.open("w", encoding="utf-8", newline="\n") as out:
        # Only conceptual cards + arXiv abstracts + Wiki chunks (strictly exclude verbatim IETF RFCs!)
        for p in clean_non_rfc_rag:
            enc = p.encode("utf-8", errors="ignore")
            out.write(p + "\n\n")
            dom_bytes += len(enc) + 2

        for repo, url, lic, exts, max_mb in BOOK_REPOS:
            docs, st = fetch_book_repo_docs(repo, url, lic, exts, max_mb)
            kept_r = 0
            for d in docs:
                if not _audit_ok(d):
                    continue
                enc = d.encode("utf-8", errors="ignore")
                out.write(d + "\n\n")
                dom_bytes += len(enc) + 2
                book_files += 1
                book_bytes += len(enc)
                kept_r += 1
            st["kept_after_audit"] = kept_r
            book_stats.append(st)

        for title, text in wiki_articles:
            doc = f"[Networking | Wikipedia: {title}]\n" + re.sub(r"\n\s*\n+", "\n", text.replace("\r", "")).strip()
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
                    hits = len(set(m.group(0).lower() for m in NET_KW_RE.finditer(txt[:6000])))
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
    log(f"[DOM-19] Wrote {DOM_OUT}: {book_files:,} book files ({book_bytes/MB:.1f} MB) + {wiki_kept:,} wiki + {ft_kept:,} arXiv full-text ({DOM_OUT.stat().st_size / MB:.2f} MB)")

    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "Weights: CC-BY-4.0 / CC-BY-SA / arXiv (NO verbatim IETF RFC prose in weights). RAG: direct rfc-editor.org RFCs (IETF TLP) + CC-BY-SA Wikipedia + arXiv. Zero GPL/IEEE paywalled PDFs; zero AI dumps.",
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
            "net_cards": len(NET_CARDS),
            "rfcs_fetched": rfcs_fetched,
            "rfcs_requested": len(RFC_LIST),
            "rfc_passages": len(clean_rfc_chunks),
            "rfc_per_doc": rfc_per_doc,
            "arxiv_abstracts": arxiv_count,
            "wiki_chunks": wiki_rag_chunks,
            "per_topic": per_topic,
            "bytes": RAG_OUT.stat().st_size,
            "sha256": sha256_file(RAG_OUT),
        },
        "domain_19": {
            "file": str(DOM_OUT),
            "book_files": book_files,
            "book_bytes": book_bytes,
            "books": book_stats,
            "wiki_articles": wiki_kept,
            "fulltext_papers": ft_kept,
            "skipped_dup": ft_dup,
            "shards": shard_stats,
            "verbatim_rfcs_included": False,
            "bytes": DOM_OUT.stat().st_size,
            "sha256": sha256_file(DOM_OUT),
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Saved manifest -> {MANIFEST_OUT} ({manifest['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
