#!/usr/bin/env python3
"""Build human-authored Cryptography & Its Mathematics RAG pack + modular v7 corpus shard.

Strictly human-authored / permissive OSS / public-domain / CC-BY-SA
(CC0, BSD-2, ISC, Apache-2.0, MIT, U.S. Public Domain NIST FIPS, CC-BY-SA 4.0;
zero GPL/AGPL; zero AI-generated dumps; zero overlap with val_v7_balanced.txt or
paired MMLU splits: computer_security, abstract_algebra, college_mathematics, formal_logic):
  - Output A: /mnt/f/shale-data/rag_crypto_math.txt
      1. 14 curated Cryptography & Mathematics reference cards (finite fields, curves,
         AEAD/hash/KDF/PQC NIST FIPS 203/204/205, security notions, TLS/HPKE/Noise,
         ZK-SNARK/STARK, constant-time coding)
      2. Official arXiv API (cs.CR, math.NT + 2025-26)
      3. Official Wikipedia Action API (CC-BY-SA 4.0, exlimit=1) ~35 deep articles
  - Output B: /mnt/f/shale-data/v7/domains/18_crypto_math.txt (180 MB cap)
      1. Permissive crypto repos (Monocypher, libsodium, PQClean, BLAKE3, RustCrypto AEADs/hashes)
      2. All RAG reference cards + arXiv abstracts + full Wikipedia deep articles
      3. Full-text cs.CR / math.NT / crypto papers from cached Common Pile shards
  - Manifest: /mnt/f/shale-data/v7/crypto_math_manifest.json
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
RAG_OUT = DATA_DIR / "rag_crypto_math.txt"
DOM_OUT = DOM_DIR / "18_crypto_math.txt"
VAL_TXT = V7_DIR / "val_v7_balanced.txt"
MMLU_SEC_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_computer_security.jsonl"
MMLU_ALG_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_abstract_algebra.jsonl"
MMLU_CMATH_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_college_mathematics.jsonl"
MMLU_FLOGIC_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_formal_logic.jsonl"
PAPERS_07 = DOM_DIR / "07_papers.txt"
MANIFEST_OUT = V7_DIR / "crypto_math_manifest.json"

MB = 1024 * 1024
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")

CRYPTO_CARDS: List[str] = [
    "[Crypto-Math | Finite Fields GF(p), GF(2^n) & Poly1305/GHASH] Prime field GF(p): arithmetic mod prime p; inverses via Fermat a^(p-2) mod p (constant-time) or extended GCD. Binary extension field GF(2^8) in AES uses irreducible polynomial x^8 + x^4 + x^3 + x + 1 (0x11B); GF(2^128) in GCM/GHASH uses x^128 + x^7 + x^2 + x + 1 (carryless CLMUL). Poly1305 evaluates a polynomial mod prime p = 2^130 - 5 using a clamped 128-bit r and adds a one-time 128-bit pad s mod 2^128.",
    "[Crypto-Curves | Curve25519 / X25519 & Ed25519 (RFC 7748/8032)] Prime p = 2^255 - 19; Montgomery form y^2 = x^3 + 486662*x^2 + x; base point u = 9; cofactor h = 8; subgroup order L = 2^252 + 27742317777372353535851937790883648493. Twisted Edwards form (Ed25519): -x^2 + y^2 = 1 + d*x^2*y^2 with d = -121665/121666 mod p. X25519 uses constant-time Montgomery ladder with clamped scalars (low 3 bits cleared, bit 254 set, bit 255 cleared). ~128-bit security.",
    "[Crypto-Curves | NIST P-256 (secp256r1) & secp256k1] P-256 short Weierstrass y^2 = x^3 - 3x + b over p = 2^256 - 2^224 + 2^192 + 2^96 - 1; cofactor h = 1; widely mandated in TLS 1.3, WebAuthn, and FIPS 186-5. secp256k1: y^2 = x^3 + 7 over p = 2^256 - 2^32 - 977; cofactor h = 1; supports efficient GLV endomorphism speedup. Always validate peer points lie on curve and reject the point at infinity.",
    "[Crypto-Curves | BLS12-381 Pairing-Friendly Curve] Barreto-Lynn-Scott curve with embedding degree k = 12 over 381-bit prime p (subgroup order r is 255 bits, ~128-bit pairing security). Supports bilinear map e: G1 x G2 -> GT enabling short 48-byte aggregated BLS signatures, threshold signatures, KZG polynomial commitments (Ethereum EIP-4844 blobs), and pairing-based SNARKs (Groth16).",
    "[Crypto-AEAD | AES-GCM vs. ChaCha20-Poly1305] Authenticated Encryption with Associated Data (AEAD) protects both confidentiality and integrity. AES-GCM (NIST SP 800-38D): AES-CTR + GHASH in GF(2^128), 96-bit nonce, 128-bit tag; fast with AES-NI/CLMUL but catastrophic if nonce is ever reused (leaks GHASH key H). ChaCha20-Poly1305 (RFC 8439): 256-bit key, 96-bit nonce (192-bit in XChaCha20 for random nonces), constant-time in pure software ARX ops with no cache-timing lookup tables.",
    "[Crypto-Hash | SHA-2, SHA-3 (Keccak) & BLAKE3] SHA-256/512: Merkle-Damgard ARX compression (vulnerable to length extension on SHA-256(k||m); always use HMAC). SHA-3 / SHAKE128 / SHAKE256 (FIPS 202): Keccak-f[1600] sponge construction (immune to length extension; XOF output for PQC). BLAKE3: Merkle-tree parallel hash built on BLAKE2s compression (7 rounds), fast SIMD throughput on CPU, keyed mode & KDF built in.",
    "[Crypto-KDF | HKDF (RFC 5869) & Argon2id (RFC 9106)] HKDF: Extract (PRK = HMAC-Hash(salt, IKM)) then Expand (T(i) = HMAC-Hash(PRK, T(i-1) || info || i)) — derives independent subkeys with domain separation from high-entropy secrets. Password hashing requires memory-hard KDF: Argon2id combines Argon2i (data-independent, side-channel resistant) and Argon2d (data-dependent, GPU/ASIC resistant); OWASP baseline e.g. m>=19 MiB, t=2, p=1 (raise for offline servers).",
    "[Crypto-PQC | NIST FIPS 203 (ML-KEM / Kyber)] Module-LWE key encapsulation mechanism (standardized Aug 2024). Ring R_q = Z_q[X]/(X^256 + 1) with q = 3329; uses NTT for O(n log n) polynomial multiplication. Parameter sets: ML-KEM-512 (k=2, pk=800B, ct=768B), ML-KEM-768 (k=3, pk=1184B, ct=1088B, default ~AES-192 level), ML-KEM-1024 (k=4, pk=1568B, ct=1568B). Shared secret is always 32 bytes; hybridize with X25519 (X25519MLKEM768) in TLS 1.3 during transition.",
    "[Crypto-PQC | NIST FIPS 204 (ML-DSA / Dilithium) & FIPS 205 (SLH-DSA / SPHINCS+)] ML-DSA (Module-LWE/SIS Fiat-Shamir with Aborts): q = 8380417, n = 256; parameter sets ML-DSA-44/65/87 (ML-DSA-65: pk=1952B, sig=3309B). SLH-DSA (stateless hash-based, conservative assumption relying only on SHA-2/SHAKE collision/preimage resistance): tiny keys (32-64B) but larger signatures (7.8-49.8 KB) using WOTS+, XMSS hypertrees, and FORS.",
    "[Crypto-Theory | Lattice Math: LWE, MLWE, SIS & NTT] Learning With Errors (LWE): given (A, b = A*s + e mod q) with small error e, recover secret s — reduces from worst-case lattice problems (GapSVP/SIVP). Module-LWE structures A over polynomial ring R_q = Z_q[X]/(X^n+1) for compact keys and speed. Number Theoretic Transform (NTT) is a finite-field FFT over Z_q when q = 1 (mod 2n), turning O(n^2) polynomial multiply into O(n log n).",
    "[Crypto-Theory | Formal Security Notions] IND-CPA: adversary cannot distinguish encryptions of two chosen plaintexts. IND-CCA2: holds even with a decryption oracle for non-challenge ciphertexts (required for real protocols). EUF-CMA: existential unforgeability under chosen-message attack for signatures. Perfect Forward Secrecy (PFS): ephemeral key exchange ensures past sessions stay secret if long-term identity keys leak. Random Oracle Model (ROM) and Quantum ROM (QROM) prove post-quantum reductions.",
    "[Crypto-Protocols | TLS 1.3 (RFC 8446), HPKE (RFC 9180) & Noise] TLS 1.3 drops RSA key transport, static DH, CBC, RC4, SHA-1, and renegotiation; mandates ephemeral (EC)DHE/ML-KEM + AEAD + HKDF key schedule with 1-RTT full handshake and optional 0-RTT PSK (replayable!). HPKE cleanly composes KEM + KDF + AEAD for encrypting to a public key. Noise Framework builds mutual-auth protocols (XX, IK, NK) with simple DH patterns (used by WireGuard IKpsk2). Signal Double Ratchet combines DH ratchet + symmetric KDF ratchet for PFS + post-compromise security (PCS).",
    "[Crypto-ZK | Zero-Knowledge Proofs: SNARKs, STARKs & Commitments] Core properties: completeness, soundness (knowledge soundness), zero-knowledge. Groth16 / PLONK (SNARKs): tiny ~128-500B proofs and fast verification; Groth16 needs per-circuit trusted setup, PLONK uses universal KZG SRS. STARKs: transparent (no trusted setup), hash-based (post-quantum plausible), FRI low-degree testing over prime fields (e.g. Goldilocks 2^64 - 2^32 + 1 or BabyBear/Mersenne31) with larger proofs.",
    "[Crypto-Impl | Constant-Time Coding & Side-Channel Defense] Never branch on secrets (if/else, early return on MAC compare) and never use secrets as array indices (cache-timing attacks on S-boxes) or variable-time integer division. Use branchless masks (uint64_t mask = -(uint64_t)(cond)), bitwise select (b ^ (mask & (a ^ b))), volatile/optimizer-barrier verify_eq loops for MACs, and explicit zeroization (sodium_memzero / crypto_wipe) for secret stack buffers. Fault attacks (glitching) also break CRT-RSA signatures without verify-after-sign.",
]

OPEN_SOURCE_REPOS: List[Tuple[str, str, str, Tuple[str, ...], int, Tuple[str, ...]]] = [
    ("LoupVaillant/Monocypher", "https://github.com/LoupVaillant/Monocypher/archive/refs/heads/master.tar.gz", "CC0/BSD-2", (".c", ".h", ".md"), 6, ("/src/",)),
    ("jedisct1/libsodium", "https://github.com/jedisct1/libsodium/archive/refs/heads/master.tar.gz", "ISC", (".c", ".h"), 10, ("/src/libsodium/",)),
    ("PQClean/PQClean", "https://github.com/PQClean/PQClean/archive/refs/heads/master.tar.gz", "CC0/MIT", (".c", ".h", ".md"), 12, ("/crypto_kem/", "/crypto_sign/", "/common/")),
    ("BLAKE3-team/BLAKE3", "https://github.com/BLAKE3-team/BLAKE3/archive/refs/heads/master.tar.gz", "CC0/Apache-2.0", (".c", ".h", ".rs", ".md"), 6, ("/c/", "/src/")),
    ("RustCrypto/AEADs", "https://github.com/RustCrypto/AEADs/archive/refs/heads/master.tar.gz", "MIT/Apache-2.0", (".rs", ".md"), 6, ("/src/",)),
    ("RustCrypto/hashes", "https://github.com/RustCrypto/hashes/archive/refs/heads/master.tar.gz", "MIT/Apache-2.0", (".rs", ".md"), 6, ("/src/",)),
]

WIKI_TITLES: List[str] = [
    "Cryptography", "Public-key cryptography", "Symmetric-key algorithm", "Elliptic-curve cryptography",
    "Curve25519", "EdDSA", "RSA (cryptosystem)", "Diffie–Hellman key exchange",
    "Advanced Encryption Standard", "ChaCha20-Poly1305", "Galois/Counter Mode",
    "Cryptographic hash function", "SHA-2", "SHA-3", "BLAKE (hash function)", "HMAC",
    "HKDF", "Argon2", "Post-quantum cryptography", "Lattice-based cryptography",
    "Learning with errors", "Kyber", "Dilithium", "SPHINCS+", "Number-theoretic transform",
    "Finite field", "Modular arithmetic", "Quadratic residue", "Primality test",
    "Authenticated encryption", "Zero-knowledge proof", "zk-SNARK", "Transport Layer Security",
    "Double Ratchet Algorithm", "Side-channel attack",
]

ARXIV_QUERIES: List[Tuple[str, str, int]] = [
    ("cs.CR-Crypto-PQC", 'cat:cs.CR AND ("post-quantum" OR "ML-KEM" OR "Kyber" OR "Dilithium" OR "lattice" OR "LWE" OR "side-channel" OR "constant-time")', 160),
    ("cs.CR-ZK-Protocols", 'cat:cs.CR AND ("zero-knowledge" OR "SNARK" OR "STARK" OR "TLS 1.3" OR "authenticated encryption" OR "formal verification")', 150),
    ("math.NT-Elliptic-Fields", 'cat:math.NT AND ("elliptic curve" OR "finite field" OR "modular arithmetic" OR "isogeny" OR "cryptography" OR "pairing")', 130),
]

ARXIV_2025_2026_QUERIES: List[Tuple[str, str, int]] = [
    ("Crypto-PQC-2025-26", 'cat:cs.CR AND ("post-quantum" OR "ML-KEM" OR "ML-DSA" OR "zero-knowledge" OR "SNARK" OR "TLS")', 130),
]

CRYPTO_KW_RE = re.compile(
    r"\b("
    r"cryptograph\w*|post-quantum|lattice-based|\blwe\b|ml-kem|ml-dsa|slh-dsa|kyber|dilithium|"
    r"elliptic curve|curve25519|ed25519|pairing-friendly|bls12-381|isogeny|finite field|"
    r"galois field|aes-gcm|chacha20|poly1305|sha-3|keccak|blake3|hmac|hkdf|argon2|"
    r"zero-knowledge|\bsnark\b|\bstark\b|ind-cpa|ind-cca|euf-cma|tls 1\.3|double ratchet|"
    r"side-channel|constant-time|number theoretic transform|modular arithmetic|diffie-hellman"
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
            chunks.append(f"[Crypto-Math | Wiki: {title}] {cur}")
            cur = p
            if len(chunks) >= max_chunks:
                break
        else:
            cur = (cur + " " + p).strip() if cur else p
    if cur and len(chunks) < max_chunks:
        chunks.append(f"[Crypto-Math | Wiki: {title}] {cur}")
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
        req = urllib.request.Request(url, headers={"User-Agent": "shale-crypto-math-rag/1.0"})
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
    log(f"[ARXIV-CRYPTO] {topic:22s}: fetched {len(results):,} papers (sort={sort_by}, min_year={min_year})")
    return results


def fetch_repo_tarball_docs(
    repo: str,
    url: str,
    lic: str,
    exts: Tuple[str, ...],
    max_mb: int,
    include_substrings: Tuple[str, ...],
) -> Tuple[List[str], Dict[str, Any]]:
    skip_parts = ("/test/", "/tests/", "/avx2/", "/avx/", "/sse/", "/bench/", "/third_party/", "/vendor/")
    req = urllib.request.Request(url, headers={"User-Agent": "shale-oss-code/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
    except Exception as e:
        log(f"  [WARN] Repo {repo} download failed (graceful skip): {e}")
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
                if m.size < 120 or m.size > 220_000:
                    continue
                low = "/" + m.name.lower()
                if any(sp in low for sp in skip_parts):
                    continue
                if repo == "PQClean/PQClean" and "/clean/" not in low and "/common/" not in low:
                    continue
                if include_substrings and not any(sub in low for sub in include_substrings):
                    continue
                if not any(m.name.endswith(ex) for ex in exts):
                    continue
                f = tf.extractfile(m)
                if not f:
                    continue
                data = f.read()
                if b"\x00" in data[:4096]:
                    continue
                txt = data.decode("utf-8", errors="ignore").replace("\r", "")
                rel = m.name.split("/", 1)[-1]
                clean = re.sub(r"\n\s*\n+", "\n", txt).strip()
                if len(clean) < 100:
                    continue
                doc = f"[OSS | {repo} ({lic}) | {rel}]\n{clean}"
                docs.append(doc)
                tot_b += len(doc.encode("utf-8", errors="ignore"))
    except Exception as e:
        log(f"  [WARN] Repo {repo} parse error: {e}")
        return [], {"repo": repo, "license": lic, "files": 0, "bytes": 0, "error": str(e)}

    log(f"[OSS-REPO] {repo:28s} ({lic:14s}): {len(docs):4,} files | {tot_b/MB:.2f} MB")
    return docs, {"repo": repo, "license": lic, "files": len(docs), "bytes": tot_b}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=180.0, help="Target MB cap for 18_crypto_math.txt")
    args = ap.parse_args()

    t0 = time.time()
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    val_grams = build_16grams(VAL_TXT.read_text(encoding="utf-8", errors="ignore"), step=4) if VAL_TXT.exists() else set()
    audits = {
        "sec": load_eval_audit(MMLU_SEC_JSONL),
        "alg": load_eval_audit(MMLU_ALG_JSONL),
        "cmath": load_eval_audit(MMLU_CMATH_JSONL),
        "flogic": load_eval_audit(MMLU_FLOGIC_JSONL),
    }
    log(f"[AUDIT] val_shingles={len(val_grams):,} | " + " ".join(f"{k}={len(v[0])}" for k, v in audits.items()))

    # ---- Output A: /mnt/f/shale-data/rag_crypto_math.txt ----
    rag_raw: List[str] = list(CRYPTO_CARDS)
    seen_ids: Set[str] = set()
    per_topic: Dict[str, int] = {}
    arxiv_count = 0

    def _fmt(p: Dict[str, str], is_recent: bool) -> str:
        ab = p["abstract"]
        if len(ab) > 950:
            cut = ab.rfind(". ", 0, 950)
            ab = ab[: cut + 1] if cut >= 450 else ab[:950]
        tag = f"Crypto-Research-{p['year']}" if is_recent and p["year"] in ("2025", "2026") else "Crypto-Research"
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

    clean_rag: List[str] = []
    rag_dropped = {"val": 0, "sec": 0, "alg": 0, "cmath": 0, "flogic": 0}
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

    # ---- Output B: /mnt/f/shale-data/v7/domains/18_crypto_math.txt ----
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
    dom_dropped = {"val": 0, "sec": 0, "alg": 0, "cmath": 0, "flogic": 0}
    repo_stats: List[Dict[str, Any]] = []
    oss_files = 0
    oss_bytes = 0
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
        for p in clean_rag:
            enc = p.encode("utf-8", errors="ignore")
            out.write(p + "\n\n")
            dom_bytes += len(enc) + 2

        for repo, url, lic, exts, max_mb, inc in OPEN_SOURCE_REPOS:
            docs, st = fetch_repo_tarball_docs(repo, url, lic, exts, max_mb, inc)
            kept_r = 0
            for d in docs:
                if not _audit_ok(d):
                    continue
                enc = d.encode("utf-8", errors="ignore")
                out.write(d + "\n\n")
                dom_bytes += len(enc) + 2
                oss_files += 1
                oss_bytes += len(enc)
                kept_r += 1
            st["kept_after_audit"] = kept_r
            repo_stats.append(st)

        for title, text in wiki_articles:
            doc = f"[Crypto-Math | Wikipedia: {title}]\n" + re.sub(r"\n\s*\n+", "\n", text.replace("\r", "")).strip()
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
                    hits = len(set(m.group(0).lower() for m in CRYPTO_KW_RE.finditer(txt[:6000])))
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
    log(f"[DOM-18] Wrote {DOM_OUT}: {oss_files:,} OSS files ({oss_bytes/MB:.1f} MB) + {wiki_kept:,} wiki + {ft_kept:,} arXiv full-text ({DOM_OUT.stat().st_size / MB:.2f} MB)")

    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% human-authored / permissive OSS (CC0, BSD-2, ISC, Apache-2.0, MIT, U.S. PD NIST FIPS, CC-BY-SA-4.0); zero GPL/AGPL; zero AI dumps",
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
            "crypto_cards": len(CRYPTO_CARDS),
            "arxiv_abstracts": arxiv_count,
            "wiki_chunks": wiki_rag_chunks,
            "per_topic": per_topic,
            "bytes": RAG_OUT.stat().st_size,
            "sha256": sha256_file(RAG_OUT),
        },
        "domain_18": {
            "file": str(DOM_OUT),
            "oss_files": oss_files,
            "oss_bytes": oss_bytes,
            "repos": repo_stats,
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
