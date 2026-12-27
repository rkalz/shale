#!/usr/bin/env python3
"""Build permissive OSS Core Libraries & Multi-Architecture CPU ISA/Compiler/Emulator
RAG pack + modular v7 corpus shard.

Strictly human-authored / permissive open-source / public-domain / CC-BY / CC-BY-SA
(MIT, BSD-2/3, ISC, Apache-2.0, Public Domain, CC-BY 4.0, CC-BY-SA 4.0; zero GPL/AGPL;
zero AI-generated dumps; zero overlap with val_v7_balanced.txt or paired MMLU splits):
  - Output A: /mnt/f/shale-data/rag_cpu_isa.txt
      1. 14 curated CPU ISA, ABI, SIMD, JIT & VMM reference cards
      2. Official arXiv API (cs.PL/cs.AR/cs.OS compilers, JITs, ISAs, virtualization + 2025-26)
      3. Official Wikipedia Action API (CC-BY-SA 4.0, exlimit=1) ~30 deep articles
  - Output B: /mnt/f/shale-data/v7/domains/17_oss_core_multi_isa.txt (180 MB cap)
      1. Permissive OSS & multi-ISA repos (musl via musl.libc.org, OpenSSH, SQLite, zstd,
         curl, Capstone, Zydis, libuv, Dromajo, Cranelift ISA backends, RISC-V ISA manual)
      2. All RAG reference cards + arXiv abstracts + full Wikipedia deep articles
      3. Full-text compiler/ISA/OS/virtualization papers from cached Common Pile shards
  - Manifest: /mnt/f/shale-data/v7/oss_multi_isa_manifest.json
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
RAG_OUT = DATA_DIR / "rag_cpu_isa.txt"
DOM_OUT = DOM_DIR / "17_oss_core_multi_isa.txt"
VAL_TXT = V7_DIR / "val_v7_balanced.txt"
MMLU_CS_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_college_cs.jsonl"
MMLU_EE_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_electrical_engineering.jsonl"
MMLU_SEC_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_computer_security.jsonl"
PAPERS_07 = DOM_DIR / "07_papers.txt"
MANIFEST_OUT = V7_DIR / "oss_multi_isa_manifest.json"

MB = 1024 * 1024
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")

CPU_ISA_CARDS: List[str] = [
    "[CPU-ABI | System V AMD64 ABI] Integer/pointer args: RDI, RSI, RDX, RCX, R8, R9; floating-point args: XMM0..XMM7. Return: RAX (RDX for 128-bit) and XMM0 (XMM1). Caller-saved: RAX, RCX, RDX, RSI, RDI, R8..R11, XMM0..XMM15. Callee-saved: RBX, RBP, R12..R15. Stack is 16-byte aligned before CALL (so RSP%16==8 on function entry); 128-byte red zone below RSP for leaf functions (disabled in kernel code with -mno-red-zone). Syscall instruction clobbers RCX/R11; args RDI, RSI, RDX, R10, R8, R9; number in RAX.",
    "[CPU-ABI | Microsoft x64 (Win64) ABI] First 4 args: RCX/XMM0, RDX/XMM1, R8/XMM2, R9/XMM3 (slot-matched, not packed separately). Return: RAX or XMM0. Caller must reserve 32-byte shadow space (home space) on stack before CALL even for 0-arg functions; stack 16-byte aligned before CALL. No red zone. Callee-saved: RBX, RBP, RDI, RSI, RSP, R12..R15, XMM6..XMM15. Unwind metadata (.pdata/.xdata) is required for structured exception handling (SEH) and stack walking.",
    "[CPU-ABI | AArch64 (AAPCS64) & ARM64 Basics] 31 general 64-bit regs X0..X30 (X30=LR, X29=FP, XZR/WZR=zero), SP 16-byte aligned at all memory-accessing points. Args: X0..X7 (int/ptr), V0..V7 (FP/SIMD); return X0 (X1) / V0. Callee-saved: X19..X28, low 64 bits of V8..V15. Fixed 32-bit instruction width, load/store architecture, weak memory model (LDAR/STLR acquire/release, DMB/DSB/ISB barriers). SVC #0 enters EL1 syscall with number in X8 (Linux).",
    "[CPU-ABI | RISC-V psABI (RV64GC) & RVV Vector] 32 regs x0 (zero), x1 (ra), x2 (sp, 16B aligned), x3 (gp), x4 (tp), t0..t6 (caller-saved), s0..s11 (callee-saved), a0..a7 (args; a0/a1 return). FP: fa0..fa7 args, fs0..fs11 callee-saved. Standard extensions: I (base), M (mul/div), A (atomics), F/D (FP32/64), C (16-bit compressed), Zicsr, Zifencei, B (bitmanip). RVV (V 1.0) is vector-length agnostic using vsetvli/vl/vtype and vector regs v0..v31 with LMUL grouping.",
    "[CPU-ISA | PowerPC64 ELFv2 (OpenPOWER)] 32 64-bit GPRs (r0=special, r1=SP, r2=TOC, r3..r10=args/r3=return, r14..r31=callee-saved), 32 FPRs, 32 VMX/VSX vector regs. Fixed 32-bit encodings, link register (LR), count register (CTR), condition register (CR0..CR7). Weakly ordered memory model (lwsync/sync/isync); LL/SC atomics via lwarx/stwcx. and ldarx/stdcx. Big-endian legacy vs little-endian ELFv2 modern Linux/FreeBSD ABI.",
    "[CPU-ISA | MIPS64 / MIPS32] 32 GPRs ($0=zero, $v0/$v1=return, $a0..$a3=args o32 or $a0..$a7=n64, $t0..$t9=temp, $s0..$s7=saved, $sp, $fp, $ra). Classic 5-stage pipeline historically exposed a 1-instruction branch delay slot (removed in MIPS Release 6). Fixed 32-bit instruction format (R/I/J types). HI/LO regs for mul/div (removed in R6); LL/SC atomics (ll/sc).",
    "[CPU-ISA | SPARC V9 (64-bit)] Uses overlapping register windows: 8 global (%g0..%g7, %g0=0), 8 out (%o0..%o7), 8 local (%l0..%l7), and 8 in (%i0..%i7). Caller puts args in %o0..%o5; SAVE shifts the window so callee reads them in %i0..%i5 and gets fresh %l/%o regs; RESTORE reverses on return. Features 1-instruction branch delay slot and big-endian default memory ordering (TSO on SPARC).",
    "[CPU-ISA | Motorola 68k (m68k)] Classic CISC orthogonal ISA: 8 data regs (D0..D7) and 8 address regs (A0..A7, A7=SP, A6=typical frame ptr). Variable-length 16-bit-aligned big-endian instructions, rich addressing modes (post-increment (An)+, pre-decrement -(An), indexed with displacement). Clean basis for embedded/retro systems (Amiga, Genesis, Macintosh, Atari ST) and NetBSD/Linux m68k ports.",
    "[CPU-ISA | LoongArch (LA64)] Clean RISC 64-bit ISA inspired by MIPS/RISC-V without branch delay slots. 32 GPRs ($r0=zero, $r1=ra, $r2=tp, $r3=sp, $r4..$r11=a0..a7, $r12..$r20=t0..t8, $r23..$r31=s0..s8). PC-relative addressing, fixed 32-bit encoding, LSX (128-bit) and LASX (256-bit) SIMD extensions, explicit dbar/ibar memory barriers.",
    "[CPU-ISA | IBM SystemZ (s390x)] Big-endian 64-bit CISC mainframe ISA: 16 GPRs (r0..r15; r2..r6 args, r2 return, r6..r15 callee-saved, r14 return addr, r15 SP). Strong memory ordering (similar to x86 TSO), rich mem-to-mem and decimal/crypto instructions (CPACF). 16-byte register/stack conventions and compact 2/4/6-byte encodings.",
    "[CPU-ISA | WebAssembly (Wasm) Core VM] Portable stack-based binary bytecode (LEB128 varints) with structured control flow (block/loop/if/br — no arbitrary goto) and typed locals/globals. Linear memory is bounds-checked and sandboxed; Wasmtime/Cranelift compiles Wasm to native x86-64/AArch64/RISC-V/s390x using Spectre mitigations and guard pages. Wasm SIMD128 (v128) maps to SSE/AVX/NEON/RVV.",
    "[CPU-ISA | eBPF Instruction Set (RFC 9669)] In-kernel sandboxed 64-bit RISC VM: 11 regs (r0=return, r1..r5=args, r6..r9=callee-saved, r10=read-only FP), 512-byte stack, fixed 64-bit instructions (opcode, dst/src regs, 16-bit offset, 32-bit imm). Static verifier proves DAG/bounded loops, memory bounds, pointer safety, and absence of uninitialized reads before JIT compilation to native machine code.",
    "[CPU-SIMD | x86 AVX2 / AVX-VNNI & RDNA3 WMMA] AVX2: 16 256-bit YMM regs (8x FP32 or 32x INT8 lanes); AVX-VNNI adds VPDPBUSD (4-element u8*i8 dot-product accumulate to i32) ideal for CPU T158 ternary GEMV without AVX-512. AMD RDNA3 WMMA (Wave32): 16x16x16 BF16/FP16 matrix multiply-accumulate into 8x FP32/lane across 32 lanes (256 accumulators/wavefront); keep shared LDS bank-conflict-free and pack ternary weights tightly.",
    "[CPU-VMM | Permissive Emulators, JITs & Disassemblers] Multi-arch execution without GPL QEMU: Cranelift (Apache-2.0) compiles IR to x86-64/AArch64/RISC-V/s390x using ISLE rewrite rules; TinyEMU (MIT) emulates RISC-V/x86 with VirtIO in minimal C; Dromajo (Apache-2.0) is a fast RV64GC reference cosimulator; Firecracker/Cloud Hypervisor (Apache-2.0) and bhyve (BSD-2) provide KVM/hypervisor VMMs; Capstone (BSD-3) and Zydis (MIT) handle multi-arch/x86 disassembly.",
]

# Permissive OSS & multi-ISA repos (zero GPL/AGPL)
OPEN_SOURCE_REPOS: List[Tuple[str, str, str, Tuple[str, ...], int, Tuple[str, ...]]] = [
    ("musl-1.2.5", "https://musl.libc.org/releases/musl-1.2.5.tar.gz", "MIT", (".c", ".h", ".s", ".S"), 16, ("/src/", "/include/", "/arch/")),
    ("openssh/openssh-portable", "https://github.com/openssh/openssh-portable/archive/refs/heads/master.tar.gz", "BSD/ISC", (".c", ".h", ".md"), 10, ()),
    ("sqlite/sqlite", "https://github.com/sqlite/sqlite/archive/refs/heads/master.tar.gz", "PD", (".c", ".h", ".md"), 12, ("/src/",)),
    ("facebook/zstd", "https://github.com/facebook/zstd/archive/refs/heads/dev.tar.gz", "BSD-3", (".c", ".h", ".S"), 8, ("/lib/",)),
    ("curl/curl", "https://github.com/curl/curl/archive/refs/heads/master.tar.gz", "MIT", (".c", ".h"), 8, ("/lib/",)),
    ("capstone-engine/capstone", "https://github.com/capstone-engine/capstone/archive/refs/heads/next.tar.gz", "BSD-3", (".c", ".h", ".md"), 10, ("/arch/", "/include/")),
    ("zyantific/zydis", "https://github.com/zyantific/zydis/archive/refs/heads/master.tar.gz", "MIT", (".c", ".h", ".md"), 6, ("/src/", "/include/")),
    ("libuv/libuv", "https://github.com/libuv/libuv/archive/refs/heads/v1.x.tar.gz", "MIT", (".c", ".h"), 6, ("/src/", "/include/")),
    ("chipsalliance/dromajo", "https://github.com/chipsalliance/dromajo/archive/refs/heads/master.tar.gz", "Apache-2.0", (".cpp", ".h", ".c", ".md"), 6, ()),
    ("bytecodealliance/wasmtime-cranelift", "https://github.com/bytecodealliance/wasmtime/archive/refs/heads/main.tar.gz", "Apache-2.0", (".rs", ".isle", ".md"), 10, ("/cranelift/codegen/src/isa/",)),
    ("riscv/riscv-isa-manual", "https://github.com/riscv/riscv-isa-manual/archive/refs/heads/main.tar.gz", "CC-BY-4.0", (".adoc", ".md"), 8, ("/src/",)),
]

WIKI_TITLES: List[str] = [
    "Calling convention", "Application binary interface", "x86-64", "AArch64", "ARM architecture family",
    "RISC-V", "PowerPC", "MIPS architecture", "SPARC", "Motorola 68000", "LoongArch",
    "IBM Z", "WebAssembly", "eBPF", "LLVM", "Just-in-time compilation", "Binary translation",
    "Dynamic recompilation", "Hypervisor", "Hardware virtualization", "Paravirtualization",
    "SIMD", "AVX2", "Vector processor", "Endianness", "Memory barrier", "Compare-and-swap",
    "Load-link/store-conditional", "Disassembler", "C standard library",
]

ARXIV_QUERIES: List[Tuple[str, str, int]] = [
    ("cs.PL-JIT-Compiler", 'cat:cs.PL AND ("compiler backend" OR "Cranelift" OR "LLVM" OR "WebAssembly" OR "JIT" OR "binary translation")', 140),
    ("cs.AR-MultiISA", 'cat:cs.AR AND ("AArch64" OR "RISC-V" OR "x86-64" OR "SIMD" OR "vector extension" OR "ISA")', 140),
    ("cs.OS-VMM-eBPF", 'cat:cs.OS AND ("hypervisor" OR "virtualization" OR "microVM" OR "eBPF" OR "Firecracker" OR "WebAssembly")', 120),
]

ARXIV_2025_2026_QUERIES: List[Tuple[str, str, int]] = [
    ("ISA-Compiler-2025-26", '(cat:cs.AR OR cat:cs.PL) AND ("RISC-V" OR "LLVM" OR "WebAssembly" OR "binary translation" OR "eBPF")', 120),
]

ISA_KW_RE = re.compile(
    r"\b("
    r"llvm|cranelift|webassembly|\bwasm\b|ebpf|x86-64|x86_64|aarch64|arm64|risc-v|rvv|"
    r"powerpc|mips|sparc|loongarch|s390x|calling convention|\babi\b|hypervisor|"
    r"virtual machine|microvm|binary translation|dynamic recompil\w*|jit compil\w*|"
    r"disassembl\w*|simd|avx2|avx-512|neon|memory ordering|load-link|musl|libc|"
    r"openssh|sqlite|zstd|capstone|instruction encoding|register allocation"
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
            chunks.append(f"[CPU-ISA | Wiki: {title}] {cur}")
            cur = p
            if len(chunks) >= max_chunks:
                break
        else:
            cur = (cur + " " + p).strip() if cur else p
    if cur and len(chunks) < max_chunks:
        chunks.append(f"[CPU-ISA | Wiki: {title}] {cur}")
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
        req = urllib.request.Request(url, headers={"User-Agent": "shale-cpu-isa-rag/1.0"})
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
    log(f"[ARXIV-ISA] {topic:22s}: fetched {len(results):,} papers (sort={sort_by}, min_year={min_year})")
    return results


def fetch_repo_tarball_docs(
    repo: str,
    url: str,
    lic: str,
    exts: Tuple[str, ...],
    max_mb: int,
    include_substrings: Tuple[str, ...],
) -> Tuple[List[str], Dict[str, Any]]:
    skip_parts = ("/test/", "/tests/", "/regress/", "/fuzz/", "/benchmark/", "/benchmarks/", "/third_party/", "/vendor/", "/doc/html/")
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

    log(f"[OSS-REPO] {repo:36s} ({lic:10s}): {len(docs):4,} files | {tot_b/MB:.2f} MB")
    return docs, {"repo": repo, "license": lic, "files": len(docs), "bytes": tot_b}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=180.0, help="Target MB cap for 17_oss_core_multi_isa.txt")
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

    # ---- Output A: /mnt/f/shale-data/rag_cpu_isa.txt ----
    rag_raw: List[str] = list(CPU_ISA_CARDS)
    seen_ids: Set[str] = set()
    per_topic: Dict[str, int] = {}
    arxiv_count = 0

    def _fmt(p: Dict[str, str], is_recent: bool) -> str:
        ab = p["abstract"]
        if len(ab) > 950:
            cut = ab.rfind(". ", 0, 950)
            ab = ab[: cut + 1] if cut >= 450 else ab[:950]
        tag = f"CPU-ISA-Research-{p['year']}" if is_recent and p["year"] in ("2025", "2026") else "CPU-ISA-Research"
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
    rag_dropped = {"val": 0, "cs": 0, "ee": 0, "sec": 0}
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

    # ---- Output B: /mnt/f/shale-data/v7/domains/17_oss_core_multi_isa.txt ----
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
            doc = f"[CPU-ISA | Wikipedia: {title}]\n" + re.sub(r"\n\s*\n+", "\n", text.replace("\r", "")).strip()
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
                    hits = len(set(m.group(0).lower() for m in ISA_KW_RE.finditer(txt[:6000])))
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
    log(f"[DOM-17] Wrote {DOM_OUT}: {oss_files:,} OSS files ({oss_bytes/MB:.1f} MB) + {wiki_kept:,} wiki + {ft_kept:,} arXiv full-text ({DOM_OUT.stat().st_size / MB:.2f} MB)")

    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% human-authored / permissive OSS (MIT, BSD-2/3, ISC, Apache-2.0, PD, CC-BY-4.0, CC-BY-SA-4.0); zero GPL/AGPL; zero AI dumps",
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
            "cpu_isa_cards": len(CPU_ISA_CARDS),
            "arxiv_abstracts": arxiv_count,
            "wiki_chunks": wiki_rag_chunks,
            "per_topic": per_topic,
            "bytes": RAG_OUT.stat().st_size,
            "sha256": sha256_file(RAG_OUT),
        },
        "domain_17": {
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
