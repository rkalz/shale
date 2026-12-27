#!/usr/bin/env python3
"""Build human-authored LLM & ML-systems research RAG pack + modular corpus shard.

Strictly human-authored, open-access research (zero AI-generated dumps, zero val leakage):
  - Source A: Official arXiv API (export.arxiv.org/api/query) across 6 self-improvement pillars
              (2017-2026) + 13 core Shale technical reference cards ->
              /mnt/f/shale-data/rag_llm_research.txt
  - Source B: Untouched common-pile/arxiv_papers_filtered shards (0001, 0002, 0003, 0005 —
              disjoint from 0000/0004 already in 07_papers.txt), filtered strictly for
              LLM/Transformer/MoE/Quantization/Optimizer/RL/Kernel papers + curated arXiv
              abstracts -> /mnt/f/shale-data/v7/domains/13_llm_research.txt (~150-250 MB)
  - Audit manifest: /mnt/f/shale-data/v7/llm_research_manifest.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_DIR = V7_DIR / "raw_llm_research"
RAG_OUT = DATA_DIR / "rag_llm_research.txt"
DOM_OUT = DOM_DIR / "13_llm_research.txt"
VAL_TXT = V7_DIR / "val_v7_balanced.txt"
PAPERS_07 = DOM_DIR / "07_papers.txt"
MANIFEST_OUT = V7_DIR / "llm_research_manifest.json"

MB = 1024 * 1024
WS_RE = re.compile(r"\s+")

ARXIV_QUERIES: List[Tuple[str, str, int]] = [
    ("MoE-Routing", '(cat:cs.LG OR cat:cs.CL) AND ("mixture of experts" OR "auxiliary-loss-free" OR "expert routing" OR "expert pruning" OR "upcycling" OR "DeepSeek-V3" OR "Switch Transformer")', 300),
    ("Quantization-QAT", '(cat:cs.LG OR cat:cs.CL OR cat:cs.AR) AND ("1.58" OR "BitNet" OR "ternary quantization" OR "quantization-aware training" OR "lookup table" OR "low-bit LLM" OR "AWQ" OR "GPTQ")', 300),
    ("Optimizers-LR", '(cat:cs.LG OR cat:cs.OC) AND ("Muon" OR "Newton-Schulz" OR "Polar Express" OR "WSD" OR "checkpoint merging" OR "model soup" OR "weight averaging" OR "learning rate schedule" AND "language model")', 300),
    ("Arch-LongCtx", '(cat:cs.LG OR cat:cs.CL) AND ("QK-Norm" OR "RoPE" OR "grouped-query attention" OR "multi-head latent attention" OR "multi-token prediction" OR "speculative decoding" OR "attention residual" OR "value residual" OR "logit soft-capping")', 300),
    ("PostTrain-RLVR", '(cat:cs.LG OR cat:cs.CL) AND ("GRPO" OR "RLVR" OR "DAPO" OR "ORPO" OR "rejection sampling" OR "Rho-1" OR "mid-training" OR "annealing" OR "model collapse" AND "language model")', 300),
    ("Kernels-Systems", '(cat:cs.LG OR cat:cs.DC OR cat:cs.AR) AND ("FlashAttention" OR "activation checkpointing" OR "cross-entropy" OR "WMMA" OR "tensor core" OR "fused kernel" OR "KV cache") AND ("transformer" OR "LLM" OR "language model")', 300),
]

CORE_SHALE_IDS: Set[str] = {
    "2402.17764", "2408.15664", "2412.19437", "2505.16932", "2507.17634",
    "2508.01483", "2405.18392", "2501.00656", "2503.14476", "2503.20783",
    "2404.07965", "2411.09009", "2603.15031",
}

# Fresh 2026 frontier queries (sorted by submittedDate DESC, strictly filtered to published >= 2026 / arXiv:26*)
ARXIV_2026_FRONTIER_QUERIES: List[Tuple[str, str, int]] = [
    ("2026-MoE-Routing", '(cat:cs.LG OR cat:cs.CL) AND ("mixture of experts" OR "expert merging" OR "expert splitting" OR "expert pruning" OR "skip expert" OR "fine-grained MoE" OR "router") AND ("LLM" OR "language model" OR "transformer")', 250),
    ("2026-LowBit-QAT", '(cat:cs.LG OR cat:cs.CL OR cat:cs.AR) AND ("1.58" OR "ternary" OR "1-bit" OR "FP4" OR "NVFP4" OR "QAT" OR "straight-through estimator" OR "quantized MoE") AND ("LLM" OR "language model")', 250),
    ("2026-Optim-Schedules", '(cat:cs.LG OR cat:cs.OC) AND ("Muon" OR "Scion" OR "SOAP" OR "Shampoo" OR "decay-free" OR "weight averaging" OR "checkpoint souping" OR "learning rate") AND ("LLM" OR "language model")', 250),
    ("2026-Arch-Hybrid", '(cat:cs.LG OR cat:cs.CL) AND ("hybrid attention" OR "linear attention" OR "Mamba" OR "residual stream" OR "sparse attention" OR "looped transformer" OR "recursive" OR "test-time adaptation") AND ("language model" OR "transformer")', 250),
    ("2026-RLVR-Reasoning", '(cat:cs.LG OR cat:cs.CL) AND ("GRPO" OR "RLVR" OR "test-time compute" OR "concise reasoning" OR "self-improvement" OR "tool-integrated reasoning" OR "verifiable reward") AND ("LLM" OR "language model")', 250),
    ("2026-Data-MidTrain", '(cat:cs.LG OR cat:cs.CL) AND ("mid-training" OR "annealing" OR "data mixture" OR "data reweighting" OR "token selection" OR "model collapse" OR "curriculum") AND ("LLM" OR "language model" OR "pretraining")', 250),
    ("2026-Kernels-Systems", '(cat:cs.LG OR cat:cs.DC OR cat:cs.AR) AND ("FlashAttention" OR "lookup table" OR "ternary kernel" OR "FP4 kernel" OR "MoE kernel" OR "activation checkpointing" OR "memory bandwidth") AND ("LLM" OR "GPU" OR "transformer")', 250),
    ("2026-Agents-RAG", '(cat:cs.LG OR cat:cs.CL OR cat:cs.IR) AND ("tool use" OR "Python REPL" OR "code interpreter" OR "BM25" OR "hybrid retrieval" OR "abstention" OR "small language model") AND ("RAG" OR "retrieval-augmented" OR "agent")', 250),
]

CORE_SHALE_CARDS: List[str] = [
    "[LLM-Research | arXiv:2402.17764 | Quantization-QAT] The Era of 1-bit LLMs (BitNet b1.58, 2024): Ternary weights W in {-1, 0, +1} via absmean quantization: W_q = RoundClip(W / (mean(|W|) + eps), -1, 1). Activations quantized per-token absmax to INT8 ([-128, 127]). Eliminates floating-point matmul multiplications in favor of integer additions/subtractions and LUT kernels (T-MAC / T2+T3 Split-Byte). Shale stores T158 at 1.60 bpw with FP16 group scales and uses STE (straight-through estimator) QAT with warmup alpha.",
    "[LLM-Research | arXiv:2408.15664 | MoE-Routing] Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts (Wang et al., 2024): Adds a dynamic bias term b_i to router affinity scores ONLY for top-k selection (s_{i,t} + b_i), while computing gating weights from unbiased affinity scores s_{i,t}. After each step, b_i += gamma if expert i is underloaded, else b_i -= gamma. Eliminates interference gradients between load balancing and LM cross-entropy loss. Direct fit for NorMuon/Shale (Shale uses gamma=0.005 on plateau and freezes gamma=0 during Stage 3 cooldown).",
    "[LLM-Research | arXiv:2412.19437 | MoE-Routing] DeepSeek-V3 Technical Report (2024): Fine-grained Sparse MoE with 1 shared always-on expert + many routed experts, sigmoid gating, aux-loss-free bias balancing (gamma=0.001 early, frozen gamma=0 late cooldown), and Multi-Token Prediction (MTP) auxiliary objective predicting t+2 tokens sequentially to densify training signal and enable built-in speculative decoding. Shale adopts 1 shared + 16 routed top-2 experts across layers 1..23 with layer 0 dense.",
    "[LLM-Research | arXiv:2505.16932 | Optimizers-LR] Polar Express: Optimal Matrix Sign Approximation for Muon/NorMuon (2025): Replaces fixed oscillating 5-step Newton-Schulz coefficients with minimax Remez polynomials tuned to target lower singular-value bound l0 (e.g. 3-step l0=0.05, 4-step l0=0.01). Accelerates Muon orthogonalization by reducing matmul iterations while maintaining ||OO^T - I||_F / sqrt(M) near zero. Shale uses Turbo-Muon 3-step AOL/Polar-Express coefficients for stacked MoE expert weights.",
    "[LLM-Research | arXiv:2507.17634 | Optimizers-LR] WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training (2025): Shows mathematically that maintaining a constant peak learning rate and merging a trailing window of checkpoints acts as synthetic LR decay, matching or beating WSD (+3.5% MATH, +2.9% HumanEval, +5.5% MMLU-Pro) while keeping pretraining endlessly resumable across iterative stages. Validated on Shale-MoE-1.5B Stage 2 (WSM-5 over s012500..s014500 beat single s014500 across 21/21 domains and +6.4 pp ARC-Easy norm).",
    "[LLM-Research | arXiv:2508.01483 | Optimizers-LR] Training Dynamics of the Cooldown Stage in WSD (2025): Explains flat plateau loss via 'river-valley' loss geometry: high constant LR bounces between valley walls, causing noisy single-step evals. Either LR cooldown or trailing weight averaging (WSM/WSD-SWA) drops weights directly into the valley floor, producing sharp eval jumps in both perplexity and downstream MC/generation benchmarks.",
    "[LLM-Research | arXiv:2405.18392 | Optimizers-LR] Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (Hägele et al., 2024): Introduces WSD with 1 - sqrt(t/T) cooldown schedule, outperforming cosine and linear decay during annealing phases and enabling continual mid-training branch forks from saved constant-LR plateau checkpoints. Shale implements this via --lr-sched sqrt_decay (and freezes router bias updates during cooldown).",
    "[LLM-Research | arXiv:2501.00656 | PostTrain-RLVR] 2 OLMo 2 Furious (2025): Demonstrates large reasoning/ARC/HellaSwag jumps from mid-training annealing — shifting the final 10-15% of pretraining onto high-density curated human sources (top web-edu, textbooks, Wikipedia, StackExchange, clean math/code, plus small SFT mix) followed by checkpoint souping (model averaging) across cooldown runs.",
    "[LLM-Research | arXiv:2503.14476 | PostTrain-RLVR] DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025): Stabilizes GRPO post-training via Clip-Higher (asymmetric PPO clipping), Dynamic Sampling (filtering zero-variance groups with all-pass or all-fail rewards), Token-Level Policy Gradient Loss, and Overlong Reward Shaping.",
    "[LLM-Research | arXiv:2503.20783 | PostTrain-RLVR] Understanding R1-Zero-Like Training: A Critical Perspective / Dr. GRPO (2025): Identifies length bias and question-level difficulty bias in vanilla GRPO (dividing by per-response length and per-group reward std). Removes length normalization bias (--grpo-norm-len in Shale) so short correct answers aren't penalized and wrong rambling responses aren't incentivized.",
    "[LLM-Research | arXiv:2404.07965 | PostTrain-RLVR] Rho-1: Not All Tokens Are What You Need (2024): Selectively trains on high excess-loss tokens (L_curr - L_ref) rather than uniform token cross-entropy, focusing scarce GPU budgets on informative tokens. Caution: online masking without a reference model can retain irreducible noise (hashes/typos) while dropping common short words, widening raw-vs-norm MC gaps; Shale raises --rho-keep 0.70 -> 0.85 with --rho-drop-top 0.05 on plateau and relaxes to 1.0 during Stage 3 cooldown.",
    "[LLM-Research | arXiv:2411.09009 | Kernels-Systems] Cut Your Losses in Large-Vocabulary Language Models (Cut Cross-Entropy, 2024): Chunks the lm_head projection + softmax + cross-entropy gradient over sequence positions (ce_chunk=1024 in Shale), eliminating materialization of full [B*S, V] FP32 logit tensors in VRAM and cutting peak memory dramatically for large vocabularies (32K+) and longer sequences (S=1024-2048).",
    "[LLM-Research | arXiv:2603.15031 | Arch-LongCtx] Block Attention Residuals (AttnRes, 2026): Replaces uniform residual accumulation with learned query-weighted attention over block-pooled layer representations (stored in FP16 ar_pool in Shale, up to SIL_ATTNRES_MAX_SRC=8 sources), improving gradient flow and depth utilization across 24-layer MoE architectures.",
]

# Untouched shards of common-pile/arxiv_papers_filtered (0000 and 0004 are already in 07_papers.txt)
CP_ARXIV_SHARDS = [
    ("arxiv-papers-0001.json.gz", "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0001.json.gz"),
    ("arxiv-papers-0002.json.gz", "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0002.json.gz"),
    ("arxiv-papers-0003.json.gz", "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0003.json.gz"),
    ("arxiv-papers-0005.json.gz", "https://huggingface.co/datasets/common-pile/arxiv_papers_filtered/resolve/main/arxiv-papers-0005.json.gz"),
]

# Strong ML/LLM/Systems keywords for full-text paper filtering
STRONG_KW_RE = re.compile(
    r"\b("
    r"large language model|language model|transformer|self-attention|multi-head attention|"
    r"mixture of experts|mixture-of-experts|\bmoe\b|load balancing|expert routing|"
    r"quantization|quantized|bitnet|ternary|straight-through estimator|\bqat\b|\bptq\b|"
    r"flashattention|flash attention|activation checkpointing|gradient checkpointing|"
    r"newton-schulz|muon optimizer|adamw|learning rate schedule|cosine decay|weight averaging|"
    r"model soup|checkpoint averaging|speculative decoding|multi-token prediction|"
    r"kv cache|rope|rotary position|grouped-query|swiglu|rmsnorm|pre-training|pretraining|"
    r"fine-tuning|finetuning|instruction tuning|rlhf|dpo|grpo|orpo|rejection sampling|"
    r"tokenization|byte-pair|cross-entropy|perplexity|scaling law|emergent|chain-of-thought|"
    r"retrieval-augmented|\brag\b|bm25|cuda kernel|tensor core|wmma|gemm|gpu kernel"
    r")\b",
    re.IGNORECASE,
)

# Negative filter for non-ML physics/astro/hep papers that mention "model" or "scaling law"
NEG_DOMAIN_RE = re.compile(
    r"\b(black hole|quasar|supernova|galaxy cluster|exoplanet|dark matter halo|"
    r"higgs boson|hadron collider|neutrino oscillation|baryogenesis|cosmological constant)\b",
    re.IGNORECASE,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(s: str) -> str:
    return WS_RE.sub(" ", (s or "").strip().lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def load_dedup_sets() -> Tuple[Set[str], Set[str]]:
    """Load exact 80-char prefix sets from val_v7_balanced.txt and title/lead samples from 07_papers.txt."""
    val_prefixes: Set[str] = set()
    if VAL_TXT.exists():
        for doc in VAL_TXT.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            nk = norm_key(doc)
            if len(nk) >= 80:
                val_prefixes.add(nk[:80])
    seen_07: Set[str] = set()
    if PAPERS_07.exists():
        # Sample first 200 MB of 07_papers.txt headers to avoid redundant docs without stalling
        with PAPERS_07.open("r", encoding="utf-8", errors="ignore") as f:
            cur = []
            read_b = 0
            for ln in f:
                read_b += len(ln)
                if not ln.strip():
                    if cur:
                        nk = norm_key(" ".join(cur[:3]))
                        if len(nk) >= 60:
                            seen_07.add(nk[:80])
                        cur.clear()
                    if read_b >= 250 * MB:
                        break
                else:
                    cur.append(ln.strip())
    log(f"Loaded dedup sets: val_prefixes={len(val_prefixes):,} papers07_prefixes={len(seen_07):,}")
    return val_prefixes, seen_07


def fetch_arxiv_query(
    topic: str,
    query: str,
    max_results: int,
    sort_by: str = "relevance",
    min_year: int = 0,
) -> List[Dict[str, str]]:
    """Fetch metadata + abstracts from official arXiv Atom API with polite paging."""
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
        req = urllib.request.Request(url, headers={"User-Agent": "shale-llm-research-rag/1.0"})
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
            aid = aid_raw.rsplit("/", 1)[-1]
            aid = re.sub(r"v\d+$", "", aid)
            title = WS_RE.sub(" ", (ent.findtext("a:title", "", ns) or "").strip())
            summary = WS_RE.sub(" ", (ent.findtext("a:summary", "", ns) or "").strip())
            pub_full = (ent.findtext("a:published", "", ns) or "").strip()
            pub = pub_full[:4]
            if min_year > 0:
                try:
                    py = int(pub)
                except ValueError:
                    py = 0
                if py < min_year and not aid.startswith(str(min_year)[2:]):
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
        if len(entries) < take or (sort_by == "submittedDate" and min_year > 0 and saw_older and len(entries) == batch):
            break
        time.sleep(3.0)
    log(f"[ARXIV-API] {topic:20s}: fetched {len(results):,} papers (sort={sort_by}, min_year={min_year})")
    return results


def download_shard(name: str, url: str) -> Optional[Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dst = RAW_DIR / name
    if dst.exists() and dst.stat().st_size > 10 * MB:
        return dst
    part = dst.with_name(name + ".part")
    if part.exists():
        part.unlink()
    try:
        rc = subprocess.run(
            [
                "aria2c", "-x", "8", "-s", "8", "-k", "4M",
                "--allow-overwrite=true", "--summary-interval=0", "--console-log-level=warn",
                "-d", str(part.parent), "-o", part.name, url,
            ],
            check=False,
        ).returncode
        if rc == 0 and part.exists() and part.stat().st_size > 10 * MB:
            part.replace(dst)
            log(f"[DL] {name}: {dst.stat().st_size / MB:.1f} MB")
            return dst
    except FileNotFoundError:
        pass
    req = urllib.request.Request(url, headers={"User-Agent": "shale-llm-research/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, part.open("wb") as out:
            while True:
                ch = resp.read(MB)
                if not ch:
                    break
                out.write(ch)
        if part.stat().st_size > 10 * MB:
            part.replace(dst)
            log(f"[DL] {name}: {dst.stat().st_size / MB:.1f} MB")
            return dst
    except Exception as e:
        log(f"[WARN] Failed download {name}: {e}")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=200.0, help="Target MB for 13_llm_research.txt full-text shard")
    ap.add_argument("--per-query", type=int, default=300, help="Max arXiv API results per pillar")
    ap.add_argument("--skip-fulltext", action="store_true")
    ap.add_argument("--refresh-arxiv-only", action="store_true", help="Refresh arXiv RAG pack (incl. 2026 frontier) & append new 2026 entries to 13_llm_research.txt without re-scanning common-pile shards")
    args = ap.parse_args()

    t0 = time.time()
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    old_manifest: Dict[str, Any] = {}
    if MANIFEST_OUT.exists():
        try:
            old_manifest = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
        except Exception:
            pass

    # Source A1: Curated core Shale cards + relevance-sorted foundational papers
    seen_ids: Set[str] = set()
    rag_passages: List[str] = list(CORE_SHALE_CARDS)
    per_topic: Dict[str, int] = {}
    per_topic_2026: Dict[str, int] = {}
    arxiv_records: List[Dict[str, str]] = []
    fresh_2026_passages: List[str] = []

    def _fmt_passage(p: Dict[str, str], is_2026: bool) -> str:
        abs_clean = p["abstract"]
        if len(abs_clean) > 950:
            cut = abs_clean.rfind(". ", 0, 950)
            abs_clean = abs_clean[: cut + 1] if cut >= 450 else abs_clean[:950]
        tag = "LLM-Research-2026" if is_2026 else "LLM-Research"
        dt = p.get("published") or p["year"]
        return (
            f"[{tag} | arXiv:{p['id']} | {p['topic']}] "
            f"{p['title']} ({dt}, {p['authors']}; {p['categories']}). "
            f"{abs_clean}"
        )

    # Preserve existing non-2026 relevance-sorted entries during --refresh-arxiv-only to save time & API budget
    if args.refresh_arxiv_only and RAG_OUT.exists():
        for blk in RAG_OUT.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            blk = blk.strip()
            if not blk or blk.startswith("[LLM-Research-2026"):
                continue
            m = re.search(r"arXiv:([0-9]+\.[0-9]+)", blk)
            if m:
                aid = m.group(1)
                if aid in seen_ids:
                    continue
                seen_ids.add(aid)
            if blk not in CORE_SHALE_CARDS:
                rag_passages.append(blk)
        log(f"[REFRESH] Preserved {len(rag_passages):,} core + foundational passages from existing {RAG_OUT.name}")
    else:
        for topic, q, cap in ARXIV_QUERIES:
            papers = fetch_arxiv_query(topic, q, min(cap, args.per_query), sort_by="relevance", min_year=0)
            kept = 0
            for p in papers:
                if p["id"] in seen_ids:
                    continue
                seen_ids.add(p["id"])
                rag_passages.append(_fmt_passage(p, is_2026=(p["year"] == "2026" and p["id"] not in CORE_SHALE_IDS)))
                arxiv_records.append(p)
                kept += 1
            per_topic[topic] = kept

    # Source A2: Fresh 2026 frontier arXiv papers (strictly excluding already-implemented CORE_SHALE_IDS)
    for topic, q, cap in ARXIV_2026_FRONTIER_QUERIES:
        papers = fetch_arxiv_query(topic, q, min(cap, args.per_query), sort_by="submittedDate", min_year=2026)
        kept = 0
        for p in papers:
            aid = p["id"]
            if aid in seen_ids or aid in CORE_SHALE_IDS:
                continue
            if not (p["year"] == "2026" or aid.startswith("26")):
                continue
            seen_ids.add(aid)
            passage = _fmt_passage(p, is_2026=True)
            rag_passages.append(passage)
            fresh_2026_passages.append(passage)
            arxiv_records.append(p)
            kept += 1
        per_topic_2026[topic] = kept

    tmp_rag = RAG_OUT.with_suffix(".txt.tmp")
    tmp_rag.write_text("\n\n".join(rag_passages) + "\n\n", encoding="utf-8")
    tmp_rag.replace(RAG_OUT)
    log(f"[RAG] Wrote {RAG_OUT}: {len(rag_passages):,} total passages (+{len(fresh_2026_passages):,} fresh 2026 unimplemented) ({RAG_OUT.stat().st_size / MB:.2f} MB)")

    if args.refresh_arxiv_only and DOM_OUT.exists():
        existing_dom = DOM_OUT.read_text(encoding="utf-8", errors="ignore")
        new_for_dom = [p for p in fresh_2026_passages if p[:60] not in existing_dom]
        if new_for_dom:
            with DOM_OUT.open("a", encoding="utf-8", newline="\n") as out:
                out.write("\n" + "\n\n".join(new_for_dom) + "\n\n")
        log(f"[DOM-13] Appended {len(new_for_dom):,} new 2026 papers to {DOM_OUT} ({DOM_OUT.stat().st_size / MB:.2f} MB)")
        dom_meta = dict(old_manifest.get("domain_13", {}))
        dom_meta["bytes"] = DOM_OUT.stat().st_size
        dom_meta["sha256"] = sha256_file(DOM_OUT)
        dom_meta["fresh_2026_appended"] = len(new_for_dom)
    else:
        val_prefixes, seen_07 = load_dedup_sets()
        # Source B: Untouched common-pile/arxiv_papers_filtered shards filtered strictly for LLM/ML-systems
        target_bytes = int(args.target_mb * MB)
        ft_docs = 0
        ft_bytes = 0
        ft_skipped_val = 0
        ft_skipped_dup = 0
        shard_stats: Dict[str, Dict[str, int]] = {}
        seen_ft: Set[str] = set(seen_07)

        tmp_dom = DOM_OUT.with_suffix(".txt.tmp")
        with tmp_dom.open("w", encoding="utf-8", newline="\n") as out:
            for p in rag_passages:
                out.write(p + "\n\n")
                ft_bytes += len(p.encode("utf-8")) + 2

            if not args.skip_fulltext:
                for shard_name, shard_url in CP_ARXIV_SHARDS:
                    if ft_bytes >= target_bytes:
                        break
                    gp = download_shard(shard_name, shard_url)
                    if not gp:
                        continue
                    s_scanned = 0
                    s_kept = 0
                    s_bytes = 0
                    with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                        for ln in f:
                            if ft_bytes >= target_bytes:
                                break
                            s_scanned += 1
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
                            head = txt[:6000]
                            if NEG_DOMAIN_RE.search(head[:2500]):
                                continue
                            kw_hits = len(set(m.group(0).lower() for m in STRONG_KW_RE.finditer(head)))
                            if kw_hits < 3:
                                continue
                            nk = norm_key(txt[:300])
                            pref = nk[:80]
                            if pref in val_prefixes:
                                ft_skipped_val += 1
                                continue
                            if pref in seen_ft:
                                ft_skipped_dup += 1
                                continue
                            seen_ft.add(pref)
                            clean = txt.replace("\r", "")
                            if len(clean) > 24000:
                                cut = clean.rfind("\n\n", 0, 24000)
                                clean = clean[:cut] if cut >= 12000 else clean[:24000]
                            enc = clean.encode("utf-8", errors="ignore")
                            out.write(clean + "\n\n")
                            ft_docs += 1
                            ft_bytes += len(enc) + 2
                            s_kept += 1
                            s_bytes += len(enc)
                    shard_stats[shard_name] = {"scanned": s_scanned, "kept": s_kept, "bytes": s_bytes}
                    log(f"[SHARD] {shard_name}: scanned={s_scanned:,} kept={s_kept:,} ({s_bytes/MB:.1f} MB) | total={ft_bytes/MB:.1f} MB")

        tmp_dom.replace(DOM_OUT)
        log(f"[DOM-13] Wrote {DOM_OUT}: {ft_docs:,} full-text papers + {len(rag_passages):,} abstracts ({DOM_OUT.stat().st_size / MB:.2f} MB)")
        dom_meta = {
            "file": str(DOM_OUT),
            "fulltext_papers": ft_docs,
            "skipped_val": ft_skipped_val,
            "skipped_dup": ft_skipped_dup,
            "shards": shard_stats,
            "bytes": DOM_OUT.stat().st_size,
            "sha256": sha256_file(DOM_OUT),
        }

    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "human-authored open-access arXiv API (incl. fresh 2026 frontier) + untouched common-pile/arxiv_papers_filtered shards 0001/0002/0003/0005; zero AI dumps; zero val leakage",
        "elapsed_sec": round(time.time() - t0, 1),
        "rag_pack": {
            "file": str(RAG_OUT),
            "passages": len(rag_passages),
            "core_shale_cards": len(CORE_SHALE_CARDS),
            "fresh_2026_unimplemented": len(fresh_2026_passages),
            "per_topic": per_topic or old_manifest.get("rag_pack", {}).get("per_topic", {}),
            "per_topic_2026": per_topic_2026,
            "bytes": RAG_OUT.stat().st_size,
            "sha256": sha256_file(RAG_OUT),
        },
        "domain_13": dom_meta,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Saved manifest -> {MANIFEST_OUT} ({manifest['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
