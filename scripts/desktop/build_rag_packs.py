#!/usr/bin/env python3
"""Build expanded offline human-curated RAG knowledge packs for Shale on F:\\shale-data\\.

Strictly human-curated / local-system / public-domain / CC-BY-SA (zero AI-generated text).
All packs use `\n\n`-separated passages with `[Pack | Topic]` provenance headers so
Shale's BM25 inverted index (`sil_rag_load`) retrieves crisp, grounded snippets.

Outputs (never touches legacy `rag_wiki.txt`):
  - /mnt/f/shale-data/rag_cli_dev.txt            (~4-5 MB: man1/2/3/5, Python stdlib/PEPs, CLI/web/GPU/sec sheets)
  - /mnt/f/shale-data/rag_reference_almanac.txt  (~2-5 MB: 118 elements, SI/NIST, math/stats, electronics/GPIO, cooking/finance/OSS/first-aid, optional WordNet/dict)
  - /mnt/f/shale-data/rag_everyday_extended.txt  (~3-4 MB: Foodista, practical SE, health/bio/OER mined from existing v7 files)
  - /mnt/f/shale-data/rag_wiki_2026.txt          (~12-14 MB v2 expansion from 06_wikipedia_2026.txt)
  - /mnt/f/shale-data/rag_manifest.json          (counts, byte sizes, SHA-256 hashes)
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import importlib
import inspect
import json
import multiprocessing
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

_PYDEPS = Path("/mnt/f/shale-data/.pydeps")
if _PYDEPS.is_dir() and str(_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_PYDEPS))

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_ADDON = V7_DIR / "raw_addon"
RAW_S23 = V7_DIR / "raw_stage2_3"
MANIFEST_PATH = DATA_DIR / "rag_manifest.json"
OPEN_RAG_NAME = "rag_open_v7.silrag"
OPEN_RAG_ATTRIBUTION = DATA_DIR / "rag_open_v7_ATTRIBUTION.md"

# Strictly local-only packs (never included in redistributable rag_open_v7.silrag)
LOCAL_ONLY_PACKS: Set[str] = {
    "rag_frontier_blogs_local.txt",
    "rag_local_custom.txt",
}

# Source-code packs separated from general knowledge indices into rag_shale_code_v7.silrag
CODE_ONLY_PACKS: Set[str] = {
    "rag_shale_codebase.txt",
}

PACK_LICENSES: Dict[str, Tuple[str, str]] = {
    "rag_wiki_2026.txt": ("CC-BY-SA 4.0", "Wikipedia 2026 encyclopedia excerpts"),
    "rag_cli_dev.txt": ("Permissive OSS / PSF / Linux man-pages", "CLI cheatsheets, Python stdlib/PEPs, Linux man pages"),
    "rag_reference_almanac.txt": ("Public Domain / CC0 1.0 / MIT", "NIST constants, SI units, periodic table, math/electronics/almanac cards"),
    "rag_everyday_extended.txt": ("CC-BY-SA 4.0 / CC-BY 3.0 / Public Domain", "Foodista, StackExchange practical Q&A, OER health/home"),
    "rag_code_se.txt": ("CC-BY-SA 4.0", "StackExchange programming Q&A digests"),
    "rag_stem_oer.txt": ("CC-BY 4.0", "OpenStax / OER STEM reference summaries"),
    "rag_howto.txt": ("CC-BY-SA 4.0 / Public Domain", "Procedural step-by-step how-to reference"),
    "rag_shale_docs.txt": ("MIT", "Shale project Markdown documentation"),
    "rag_shale_codebase.txt": ("MIT", "Shale project source code"),
    "rag_llm_research.txt": ("MIT / CC0 1.0", "Shale architecture cards + arXiv API metadata/abstracts"),
    "rag_astronomy.txt": ("Public Domain / CC0 1.0 / CC-BY 4.0", "NASA NSSDC/Exoplanet Archive, OpenStax Astronomy, arXiv astro-ph abstracts"),
    "rag_ancient_linguistics.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "Curated dossiers, Project Gutenberg, Wikipedia, arXiv abstracts"),
    "rag_systems_hw_fpga.txt": ("MIT / BSD / Apache-2.0 / CC0 1.0 / CC-BY-SA 4.0", "Permissive OSS/RTL cards, Wikipedia, arXiv cs.AR/cs.OS abstracts"),
    "rag_cpu_isa.txt": ("MIT / CC0 1.0 / CC-BY-SA 4.0", "ABI/ISA cards, Wikipedia, arXiv cs.PL/cs.AR/cs.OS abstracts"),
    "rag_crypto_math.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "NIST FIPS/curve cards, Wikipedia, arXiv cs.CR/math.NT abstracts"),
    "rag_ietf_rfcs.txt": ("IETF Trust Legal Provisions / CC0 1.0 / CC-BY-SA 4.0", "Verbatim unmodified IETF RFCs + networking cards, Wikipedia, arXiv abstracts"),
    "rag_ethics_philosophy.txt": ("MIT / CC0 1.0 / CC-BY-SA 4.0", "Philosophy/logic cards, Wikipedia, arXiv math.LO/cs.CY abstracts"),
    "rag_literature_poetry.txt": ("Public Domain / MIT / CC-BY-SA 4.0", "Literary device/meter cards & Wikipedia"),
    "rag_us_law.txt": ("Public Domain", "U.S. Government works (Constitution, federal statutes, SCOTUS & circuit opinions)"),
    "rag_medicine_biomed.txt": ("Public Domain / CC-BY 4.0 / CC-BY-SA 4.0", "NIH/MedlinePlus/PubMed OA/OpenStax (informational only)"),
    "rag_econ_finance.txt": ("Public Domain / CC0 1.0 / CC-BY 4.0 / CC-BY-SA 4.0", "OpenStax Economics, Fed/CBO fiscal & monetary policy refs, FRED/SEC educational refs, arXiv abstracts (CC0) & Wikipedia"),
    "rag_sports.txt": ("Public Domain / CC-BY-SA 4.0", "Curated rules/history cards & Wikipedia"),
    "rag_weather_meteorology.txt": ("Public Domain / CC-BY-SA 4.0", "NOAA/NWS meteorology refs, curated cards & Wikipedia"),
    "rag_world_religions.txt": ("Public Domain / CC-BY-SA 4.0", "Neutral comparative theology cards & Wikipedia"),
    "rag_retro_sdks.txt": ("MIT / CC0 1.0 / CC-BY-SA 4.0", "Original legacy PC/Mac/console/handheld API, open homebrew SDK, period-native & cross-buildchain, and emulator/GDB reference cards + Wikipedia"),
    "rag_zoning_construction.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "U.S. zoning & construction cards (all 39 cities >500K), Strong Towns (CC-BY-SA 4.0), HUD PD&R (PD), arXiv abstracts (CC0) & Wikipedia"),
    "rag_urban_crime_homelessness.txt": ("Public Domain / CC0 1.0 / CC-BY-SA 4.0", "Federal/state/city crime, homelessness, judicial policy & recidivism cards, BJS/USSC/HUD PD refs, arXiv abstracts (CC0) & Wikipedia"),
}

MB = 1024 * 1024

GEO_STUB_RE = re.compile(
    r"\b(is a commune in|is a municipality in|is a village in|is a town in|is a census-designated place in|"
    r"is an unincorporated community in|is a hamlet in|is a civil parish in|is a barangay in|"
    r"is a district in the|is a populated place in|is a ghost town in)\b",
    re.IGNORECASE,
)
WS_RE = re.compile(r"[ \t]+")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(1 * MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def clean_passage(text: str, max_chars: int = 950) -> str:
    t = text.replace("\r", "").replace("\n\n", "\n").strip()
    t = re.sub(r"\n{2,}", "\n", t)
    t = WS_RE.sub(" ", t).strip()
    if len(t) > max_chars:
        cut = t.rfind(". ", 0, max_chars)
        t = t[: cut + 1] if cut >= max_chars // 2 else t[:max_chars]
    return t.strip()


def write_pack(path: Path, passages: List[str]) -> Dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = []
    seen: Set[int] = set()
    for p in passages:
        cp = clean_passage(p, max_chars=1100)
        if len(cp) < 35:
            continue
        h = hash(cp[:160].lower())
        if h in seen:
            continue
        seen.add(h)
        cleaned.append(cp)
    body = "\n\n".join(cleaned) + ("\n\n" if cleaned else "")
    tmp = path.with_suffix(".txt.tmp")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(path)
    info = {
        "file": path.name,
        "passages": len(cleaned),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }
    log(f"[PACK] {path.name}: {len(cleaned):,} passages | {info['bytes']/MB:.2f} MB")
    return info


# ---------------------------------------------------------------------------
# Fast pure-Python troff/man-page extractor
# ---------------------------------------------------------------------------
TROFF_ESC_RE = re.compile(r"\\f[A-Z0-9]|\\f\([^)]+\)|\\\*\([^)]+\)|\\\(|\s*\\&|\\[eE\-~^|]")


def strip_troff(line: str) -> str:
    s = line
    s = re.sub(r"\\f\[[^\]]*\]|\\f\([A-Za-z0-9]{2}|\\f[A-Za-z0-9]", "", s)
    s = re.sub(r"\\\(em|\\\(en|\\\(mi|\\\-", "-", s)
    s = re.sub(r"\\\(dq", '"', s)
    s = re.sub(r"\\\(aq|\\\(cq|\\\(lq|\\\(rq", "'", s)
    s = re.sub(r"\\\(bu", "*", s)
    s = re.sub(r"\\\(co", "(c)", s)
    s = re.sub(r"\\\(rs|\\e", r"\\", s)
    s = re.sub(r"\\&|\\:", "", s)
    s = re.sub(r"\\s[+-]?\d+", "", s)
    s = re.sub(r'\\["#].*$', "", s)
    return s.strip()


def parse_man_gz(path: Path) -> Optional[str]:
    try:
        raw = gzip.open(path, "rt", encoding="utf-8", errors="ignore").read(40000)
    except Exception:
        return None
    if raw.lstrip().startswith(".so "):
        return None
    name = path.name.replace(".gz", "")
    sections: Dict[str, List[str]] = {}
    cur = "HEADER"
    for line in raw.splitlines():
        if line.startswith('.\\"') or line.startswith("'\\\""):
            continue
        if line.startswith("."):
            parts = line[1:].strip().split(None, 1)
            if not parts:
                continue
            cmd = parts[0]
            arg = strip_troff(parts[1]).strip('"') if len(parts) > 1 else ""
            if cmd in ("SH", "Sh"):
                cur = arg.upper()
                sections.setdefault(cur, [])
            elif cmd in ("SS", "Ss", "TP", "IP", "PP", "LP", "P", "Pp", "Bl", "El", "It"):
                if arg:
                    sections.setdefault(cur, []).append(arg)
            elif cmd in ("B", "BI", "BR", "I", "IR", "IB", "RB", "RI", "Nm", "Nd", "Fl", "Ar", "Fn", "Fa", "Ft", "In", "Sy", "Pa", "Li", "Ql", "Cm", "Ic", "Ev", "Va", "Dv"):
                if arg:
                    cleaned = re.sub(r'"', "", arg)
                    if cmd == "Fl":
                        cleaned = "-" + cleaned.split()[0] if cleaned else ""
                    sections.setdefault(cur, []).append(cleaned)
        else:
            s = strip_troff(line)
            if s:
                sections.setdefault(cur, []).append(s)

    keep = []
    for key in ("NAME", "SYNOPSIS", "DESCRIPTION", "OPTIONS", "RETURN VALUE"):
        vals = sections.get(key, [])
        if vals:
            txt = " ".join(vals)
            txt = WS_RE.sub(" ", txt).strip()
            if txt:
                keep.append(f"{key}: {txt[:320]}")
    if not keep:
        return None
    sec_num = path.parent.name.replace("man", "")
    return f"[Man({sec_num}) | {name}] " + " | ".join(keep)


# ---------------------------------------------------------------------------
# Curated technical / CLI / Web / GPU / Security quick-ref sheets
# ---------------------------------------------------------------------------
CLI_DEV_SHEETS: List[str] = [
    "[CLI | Git Essentials] git status -s (short status); git diff --staged (cached diff); git switch -c branch (new branch); git log --oneline -n 20; git add -p (stage hunks); git commit --amend --no-edit; git stash push -m 'msg' / git stash pop; git rebase -i HEAD~3; git cherry-pick <sha>; git bisect start/bad/good; git restore --staged <file>; git reflog (recover lost commits); git worktree add ../dir branch; git blame -L 10,30 file.",
    "[CLI | PowerShell 5.1/7] Get-ChildItem -Recurse -Filter *.c; Select-String -Path src\\* -Pattern foo -Context 2; Get-Content file -Tail 30 -Wait; Get-Process | Sort-Object CPU -Desc | Select-Object -First 10; Get-Item file | Select Length,LastWriteTime; New-Item -ItemType Directory -Force path; Remove-Item -Force -Recurse path; Test-Path p; ConvertFrom-Json / ConvertTo-Json -Depth 6; Invoke-RestMethod url; Note PS 5.1 uses ';' not '&&'/'||', check $LASTEXITCODE or $?, and uses -ErrorAction SilentlyContinue.",
    "[CLI | SSH / SCP / Rsync] ssh -p 22 -i key user@host 'cmd'; ssh -L 8080:127.0.0.1:8080 user@host (local forward); ssh -R 9000:127.0.0.1:9000 user@host (remote forward); ssh -N -D 1080 user@host (SOCKS proxy); ssh-keygen -t ed25519 -C 'note'; scp -r src user@host:dst; rsync -avhP --delete --exclude='.git' src/ dst/; ControlMaster auto / ControlPersist 10m in ~/.ssh/config.",
    "[CLI | Awk, Sed, Grep, Ripgrep, JQ] grep -rnE 'pat' dir/; rg -n --glob '*.c' pat; sed -i 's/old/new/g' file; sed -n '10,25p' file; awk -F',' '{sum+=$3} END{print sum}' f.csv; awk 'NF && !seen[$0]++' f (dedup preserving order); jq -r '.items[] | [.id,.name] | @tsv' f.json; jq 'select(.score > 0.8)' f.json; jq -s 'add' a.json b.json.",
    "[CLI | Tar, Find, Compression] tar -czf out.tar.gz dir/; tar -xzf in.tar.gz -C dst/; tar --zstd -cf out.tar.zst dir/; zstd -T0 -d file.zst; find . -type f -name '*.py' -mtime -7; find . -type f -size +100M -exec ls -lh {} +; du -sh * | sort -h; aria2c -x 8 -s 8 -k 1M --continue=true URL; sha256sum file.",
    "[CLI | FFmpeg Common Recipes] Transcode H.264/AAC: ffmpeg -i in.mov -c:v libx264 -crf 20 -preset medium -c:a aac -b:a 160k out.mp4. Trim without re-encode: ffmpeg -ss 00:01:00 -to 00:02:30 -i in.mp4 -c copy out.mp4. Extract audio: ffmpeg -i in.mp4 -vn -c:a libmp3lame -q:a 2 out.mp3. Resize 1080p: -vf scale=1920:-2. Frames to PNG: ffmpeg -i in.mp4 -vf fps=1 frame_%04d.png. Concat list: ffmpeg -f concat -safe 0 -i list.txt -c copy out.mp4.",
    "[CLI | Docker & Systemd & Cron] docker build -t img .; docker run --rm -it -p 8080:8080 -v $PWD:/app img; docker compose up -d / logs -f / down; docker ps -a; docker exec -it ctr bash; docker system df. systemctl status/start/stop/restart/enable svc; journalctl -u svc -f -n 100 --since '1 hour ago'. Cron syntax: 'min hour dom mon dow cmd' (e.g. '*/15 * * * *' every 15m, '0 3 * * 1' Mon 03:00, '0 0 1 * *' monthly).",
    "[CLI | SQLite Quick-Ref] sqlite3 db.sqlite '.tables' '.schema tbl' '.headers on' '.mode column'. Pragmas for speed/safety: PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;. Export CSV: .mode csv; .output out.csv; SELECT * FROM tbl;. Import CSV: .mode csv; .import in.csv tbl. Inspect plan: EXPLAIN QUERY PLAN SELECT ....",
    "[CLI | Regular Expressions (PCRE/Python/RE2)] Anchors: ^ start, $ end, \\b word boundary. Classes: \\d digit, \\w word, \\s whitespace, [A-Za-z0-9_], [^x] negated. Quantifiers: * 0+, + 1+, ? 0/1, {m,n} range, lazy *?/+?/??. Groups: (cap), (?:noncap), (?P<name>pat), backref \\1. Lookaround: (?=pos), (?!neg), (?<=behind), (?<!negbehind). Flags: (?i) case-insensitive, (?m) multiline, (?s) dotall.",
    "[Web | HTTP Status Codes] 2xx: 200 OK, 201 Created, 202 Accepted, 204 No Content, 206 Partial Content. 3xx: 301 Moved Permanently, 302 Found, 304 Not Modified, 307 Temporary Redirect (keep method), 308 Permanent Redirect (keep method). 4xx: 400 Bad Request, 401 Unauthorized (auth needed), 403 Forbidden (authz denied), 404 Not Found, 405 Method Not Allowed, 408 Timeout, 409 Conflict, 413 Payload Too Large, 422 Unprocessable Entity, 429 Too Many Requests. 5xx: 500 Internal Server Error, 502 Bad Gateway, 503 Service Unavailable, 504 Gateway Timeout.",
    "[Web | Common MIME Types] text/html, text/plain, text/css, text/javascript, text/csv, application/json, application/xml, application/pdf, application/octet-stream, application/zip, application/gzip, application/zstd, application/wasm, application/x-www-form-urlencoded, multipart/form-data, image/png, image/jpeg, image/webp, image/svg+xml, image/avif, audio/mpeg, audio/ogg, audio/flac, video/mp4, video/webm, font/woff2.",
    "[Web | Modern HTML/CSS Reference] Semantic HTML: <header>, <nav>, <main>, <article>, <section>, <aside>, <footer>, <dialog>, <details>/<summary>, <template>. CSS Layout: display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:1rem; flexbox justify-content/align-items; container queries @container (min-width:400px); CSS custom properties --var; color-scheme:light dark; @media (prefers-color-scheme:dark); aspect-ratio:16/9; clamp(1rem,2.5vw,2rem); CSS :has() selector.",
    "[Lang | C99/C11 & POSIX Essentials] Fixed-width ints <stdint.h>: int32_t, uint64_t, size_t, ptrdiff_t; format macros <inttypes.h> PRIu64/PRId64. Memory: malloc/calloc/realloc/free, memcpy (non-overlap), memmove (overlap), memset, aligned_alloc(align,sz) (C11). Atomics <stdatomic.h>. Strings: snprintf(buf,cap,...), strtol/strtod, strcmp/strncmp, strstr. POSIX: open/read/write/close, mmap/munmap, pthread_create/join/mutex, clock_gettime(CLOCK_MONOTONIC).",
    "[Lang | Rust / Zig / JS / TS Idioms] Rust: Result<T,E> with ?, Option<T>, match exhaustive, Ownership/borrowing (&T shared, &mut T unique), Vec/HashMap/String/&str, cargo build --release / test / clippy. Zig: comptime, explicit Allocator, errdefer, try/catch, slices []const T, @intCast/@as, zig build test. JS/TS: const/let, async/await, Promise.allSettled, Map/Set, optional chaining ?., nullish coalescing ??, destructuring, TypeScript discriminated unions, Record<K,V>, Partial<T>, Pick<T,K>, Omit<T,K>.",
    "[Graphics | Vulkan / D3D12 / HLSL Quick-Ref] Vulkan: VkInstance -> VkPhysicalDevice -> VkDevice/VkQueue -> VkCommandPool/Buffer -> VkDescriptorSetLayout/PipelineLayout -> VkComputePipeline; barriers vkCmdPipelineBarrier (COMPUTE_SHADER_BIT SHADER_WRITE->SHADER_READ); RDNA3 Wave32 subgroupSize=32; VK_KHR_cooperative_matrix 16x16x16 FP16->FP32 WMMA. D3D12: ID3D12Device -> CommandQueue/Allocator/List -> RootSignature + Compute PSO -> ResourceBarrier(UAV/COPY_SRC/DEST); HLSL SM 6.6 cs_6_6, RWStructuredBuffer/StructuredBuffer, [numthreads(x,y,z)], WaveReadLaneAt/WaveActiveSum, -enable-16bit-types.",
    "[Systems | OSDev / Boot / Preservation] x86-64 boot: UEFI GOP -> ExitBootServices -> 4-level paging (PML4/PDPT/PD/PT, 4KB/2MB pages) -> GDT/IDT/TSS -> APIC timer. ELF64 header magic 0x7f ELF, program headers PT_LOAD. Coreboot stages: bootblock -> romstage (DRAM init) -> ramstage (PCI/ACPI) -> payload (SeaBIOS/Tianocore/LinuxBoot). OpenWrt: uci show/set/commit, opkg update/install, sysupgrade. postmarketOS: pmbootstrap init/build/install/flasher.",
    "[Security | OWASP Top 10 & CWE Top 25 (Defensive)] OWASP: A01 Broken Access Control (IDOR, missing authz), A02 Cryptographic Failures (weak hashes, plaintext secrets), A03 Injection (SQLi/XSS/CMDi -> use parameterized queries, output encoding, allowlists), A04 Insecure Design, A05 Security Misconfiguration, A06 Vulnerable Components, A07 Identification/Auth Failures, A08 Software/Data Integrity, A09 Logging/Monitoring Failures, A10 SSRF. High-freq CWEs: CWE-787 OOB Write, CWE-79 XSS, CWE-89 SQLi, CWE-416 Use-After-Free, CWE-78 OS Cmd Injection, CWE-20 Improper Input Validation, CWE-125 OOB Read, CWE-22 Path Traversal, CWE-352 CSRF, CWE-434 File Upload, CWE-862 Missing Authz, CWE-190 Integer Overflow.",
    "[Security | MITRE ATT&CK Tactics & Sigma/YARA] ATT&CK 14 Tactics: Reconnaissance, Resource Development, Initial Access, Execution, Persistence, Privilege Escalation, Defense Evasion, Credential Access, Discovery, Lateral Movement, Collection, Command and Control, Exfiltration, Impact. YARA rule: rule Name { meta: desc='...' strings: $a='txt' nocase $b={6A 40 68} condition: any of them }. Sigma rule: title/logsource(product,category)/detection(selection,condition: selection)/level(low..critical).",
]

# ---------------------------------------------------------------------------
# Curated Almanac tables (118 elements, SI/NIST, math, electronics, cooking, finance, OSS, first aid)
# ---------------------------------------------------------------------------
PERIODIC_ELEMENTS = [
    (1,"H","Hydrogen",1.008,"nonmetal"),(2,"He","Helium",4.0026,"noble gas"),(3,"Li","Lithium",6.94,"alkali metal"),(4,"Be","Beryllium",9.0122,"alkaline earth"),
    (5,"B","Boron",10.81,"metalloid"),(6,"C","Carbon",12.011,"nonmetal"),(7,"N","Nitrogen",14.007,"nonmetal"),(8,"O","Oxygen",15.999,"nonmetal"),
    (9,"F","Fluorine",18.998,"halogen"),(10,"Ne","Neon",20.180,"noble gas"),(11,"Na","Sodium",22.990,"alkali metal"),(12,"Mg","Magnesium",24.305,"alkaline earth"),
    (13,"Al","Aluminium",26.982,"post-transition"),(14,"Si","Silicon",28.085,"metalloid"),(15,"P","Phosphorus",30.974,"nonmetal"),(16,"S","Sulfur",32.06,"nonmetal"),
    (17,"Cl","Chlorine",35.45,"halogen"),(18,"Ar","Argon",39.948,"noble gas"),(19,"K","Potassium",39.098,"alkali metal"),(20,"Ca","Calcium",40.078,"alkaline earth"),
    (21,"Sc","Scandium",44.956,"transition"),(22,"Ti","Titanium",47.867,"transition"),(23,"V","Vanadium",50.942,"transition"),(24,"Cr","Chromium",51.996,"transition"),
    (25,"Mn","Manganese",54.938,"transition"),(26,"Fe","Iron",55.845,"transition"),(27,"Co","Cobalt",58.933,"transition"),(28,"Ni","Nickel",58.693,"transition"),
    (29,"Cu","Copper",63.546,"transition"),(30,"Zn","Zinc",65.38,"transition"),(31,"Ga","Gallium",69.723,"post-transition"),(32,"Ge","Germanium",72.630,"metalloid"),
    (33,"As","Arsenic",74.922,"metalloid"),(34,"Se","Selenium",78.971,"nonmetal"),(35,"Br","Bromine",79.904,"halogen"),(36,"Kr","Krypton",83.798,"noble gas"),
    (37,"Rb","Rubidium",85.468,"alkali metal"),(38,"Sr","Strontium",87.62,"alkaline earth"),(39,"Y","Yttrium",88.906,"transition"),(40,"Zr","Zirconium",91.224,"transition"),
    (41,"Nb","Niobium",92.906,"transition"),(42,"Mo","Molybdenum",95.95,"transition"),(43,"Tc","Technetium",98.0,"transition"),(44,"Ru","Ruthenium",101.07,"transition"),
    (45,"Rh","Rhodium",102.91,"transition"),(46,"Pd","Palladium",106.42,"transition"),(47,"Ag","Silver",107.87,"transition"),(48,"Cd","Cadmium",112.41,"transition"),
    (49,"In","Indium",114.82,"post-transition"),(50,"Sn","Tin",118.71,"post-transition"),(51,"Sb","Antimony",121.76,"metalloid"),(52,"Te","Tellurium",127.60,"metalloid"),
    (53,"I","Iodine",126.90,"halogen"),(54,"Xe","Xenon",131.29,"noble gas"),(55,"Cs","Caesium",132.91,"alkali metal"),(56,"Ba","Barium",137.33,"alkaline earth"),
    (57,"La","Lanthanum",138.91,"lanthanide"),(58,"Ce","Cerium",140.12,"lanthanide"),(59,"Pr","Praseodymium",140.91,"lanthanide"),(60,"Nd","Neodymium",144.24,"lanthanide"),
    (61,"Pm","Promethium",145.0,"lanthanide"),(62,"Sm","Samarium",150.36,"lanthanide"),(63,"Eu","Europium",151.96,"lanthanide"),(64,"Gd","Gadolinium",157.25,"lanthanide"),
    (65,"Tb","Terbium",158.93,"lanthanide"),(66,"Dy","Dysprosium",162.50,"lanthanide"),(67,"Ho","Holmium",164.93,"lanthanide"),(68,"Er","Erbium",167.26,"lanthanide"),
    (69,"Tm","Thulium",168.93,"lanthanide"),(70,"Yb","Ytterbium",173.05,"lanthanide"),(71,"Lu","Lutetium",174.97,"lanthanide"),(72,"Hf","Hafnium",178.49,"transition"),
    (73,"Ta","Tantalum",180.95,"transition"),(74,"W","Tungsten",183.84,"transition"),(75,"Re","Rhenium",186.21,"transition"),(76,"Os","Osmium",190.23,"transition"),
    (77,"Ir","Iridium",192.22,"transition"),(78,"Pt","Platinum",195.08,"transition"),(79,"Au","Gold",196.97,"transition"),(80,"Hg","Mercury",200.59,"transition"),
    (81,"Tl","Thallium",204.38,"post-transition"),(82,"Pb","Lead",207.2,"post-transition"),(83,"Bi","Bismuth",208.98,"post-transition"),(84,"Po","Polonium",209.0,"post-transition"),
    (85,"At","Astatine",210.0,"halogen"),(86,"Rn","Radon",222.0,"noble gas"),(87,"Fr","Francium",223.0,"alkali metal"),(88,"Ra","Radium",226.0,"alkaline earth"),
    (89,"Ac","Actinium",227.0,"actinide"),(90,"Th","Thorium",232.04,"actinide"),(91,"Pa","Protactinium",231.04,"actinide"),(92,"U","Uranium",238.03,"actinide"),
    (93,"Np","Neptunium",237.0,"actinide"),(94,"Pu","Plutonium",244.0,"actinide"),(95,"Am","Americium",243.0,"actinide"),(96,"Cm","Curium",247.0,"actinide"),
    (97,"Bk","Berkelium",247.0,"actinide"),(98,"Cf","Californium",251.0,"actinide"),(99,"Es","Einsteinium",252.0,"actinide"),(100,"Fm","Fermium",257.0,"actinide"),
    (101,"Md","Mendelevium",258.0,"actinide"),(102,"No","Nobelium",259.0,"actinide"),(103,"Lr","Lawrencium",266.0,"actinide"),(104,"Rf","Rutherfordium",267.0,"transition"),
    (105,"Db","Dubnium",268.0,"transition"),(106,"Sg","Seaborgium",269.0,"transition"),(107,"Bh","Bohrium",270.0,"transition"),(108,"Hs","Hassium",277.0,"transition"),
    (109,"Mt","Meitnerium",278.0,"transition"),(110,"Ds","Darmstadtium",281.0,"transition"),(111,"Rg","Roentgenium",282.0,"transition"),(112,"Cn","Copernicium",285.0,"transition"),
    (113,"Nh","Nihonium",286.0,"post-transition"),(114,"Fl","Flerovium",289.0,"post-transition"),(115,"Mc","Moscovium",290.0,"post-transition"),(116,"Lv","Livermorium",293.0,"post-transition"),
    (117,"Ts","Tennessine",294.0,"halogen"),(118,"Og","Oganesson",294.0,"noble gas"),
]

ALMANAC_SHEETS: List[str] = [
    "[Almanac | SI Prefixes & Binary Units] quecto q 1e-30, ronto r 1e-27, yocto y 1e-24, zepto z 1e-21, atto a 1e-18, femto f 1e-15, pico p 1e-12, nano n 1e-9, micro u 1e-6, milli m 1e-3, centi c 1e-2, deci d 1e-1, deca da 1e1, hecto h 1e2, kilo k 1e3, mega M 1e6, giga G 1e9, tera T 1e12, peta P 1e15, exa E 1e18, zetta Z 1e21, yotta Y 1e24, ronna R 1e27, quetta Q 1e30. Binary IEC: KiB=1024, MiB=1024^2, GiB=1024^3, TiB=1024^4 bytes.",
    "[Almanac | Unit Conversions] Length: 1 in=2.54 cm, 1 ft=0.3048 m, 1 yd=0.9144 m, 1 mi=1.609344 km, 1 nmi=1.852 km. Mass: 1 oz=28.3495 g, 1 lb=0.45359237 kg, 1 st=14 lb=6.35029 kg. Volume: 1 tsp=4.929 mL, 1 tbsp=14.787 mL=3 tsp, 1 fl oz(US)=29.5735 mL, 1 cup(US)=236.588 mL=16 tbsp, 1 US gal=3.78541 L, 1 Imp gal=4.54609 L. Temp: F=C*9/5+32, C=(F-32)*5/9, K=C+273.15. Pressure: 1 atm=101325 Pa=1.01325 bar=14.6959 psi=760 mmHg. Energy/Power: 1 cal=4.184 J, 1 kcal=4184 J, 1 Wh=3600 J, 1 kWh=3.6 MJ, 1 BTU=1055.06 J, 1 hp=745.7 W.",
    "[Science | NIST Physical Constants (CODATA 2022)] Speed of light c=299,792,458 m/s (exact). Planck h=6.62607015e-34 J*s (exact), hbar=1.054571817e-34 J*s. Elementary charge e=1.602176634e-19 C (exact). Boltzmann k_B=1.380649e-23 J/K (exact). Avogadro N_A=6.02214076e23 mol^-1 (exact). Gas R=8.314462618 J/(mol*K). Gravitational G=6.67430e-11 m^3/(kg*s^2). Standard gravity g0=9.80665 m/s^2. Electron mass m_e=9.1093837139e-31 kg. Proton mass m_p=1.67262192595e-27 kg. Vacuum permittivity eps0=8.8541878188e-12 F/m. Vacuum permeability mu0=1.25663706127e-6 N/A^2. Stefan-Boltzmann sigma=5.670374419e-8 W/(m^2*K^4).",
    "[Almanac | NATO Phonetic & Morse Code] NATO: A Alpha, B Bravo, C Charlie, D Delta, E Echo, F Foxtrot, G Golf, H Hotel, I India, J Juliett, K Kilo, L Lima, M Mike, N November, O Oscar, P Papa, Q Quebec, R Romeo, S Sierra, T Tango, U Uniform, V Victor, W Whiskey, X X-ray, Y Yankee, Z Zulu. Morse: A.- B-... C-.-. D-.. E. F..-. G--. H.... I.. J.--- K-.- L.-.. M-- N-. O--- P.--. Q--.- R.-. S... T- U..- V...- W.-- X-..- Y-.-- Z--.. 0----- 1.---- 2..--- 3...-- 4....- 5..... 6-.... 7--... 8---.. 9----. SOS ...---...",
    "[Almanac | ASCII Control & Printable Map] Control: 0 NUL, 7 BEL, 8 BS, 9 HT(\\t), 10 LF(\\n), 13 CR(\\r), 27 ESC, 32 SP, 127 DEL. Printable ranges: 33-47 punct(!-/), 48-57 digits(0-9, 0x30-0x39), 58-64 punct(:-@), 65-90 uppercase(A-Z, 0x41-0x5A), 91-96 punct([-`), 97-122 lowercase(a-z, 0x61-0x7A), 123-126 punct({-~). Case flip: ch ^ 0x20. UTF-8: 1 byte 0xxxxxxx (U+0000..007F), 2 bytes 110xxxxx 10xxxxxx, 3 bytes 1110xxxx 10xxxxxx 10xxxxxx, 4 bytes 11110xxx ...",
    "[Almanac | Travel Plug Types, Voltages & Timezones] US/Canada/Mexico: Type A/B 120V 60Hz (UTC-5 to -8 / -10). UK/Ireland/Singapore/HK: Type G 230V 50Hz. EU (France/Germany/Spain/Italy): Type C/E/F 230V 50Hz (CET UTC+1 / CEST UTC+2). Japan: Type A/B 100V (50Hz east / 60Hz west, JST UTC+9). Australia/NZ: Type I 230V 50Hz (AEST UTC+10). India: Type C/D/M 230V 50Hz (IST UTC+5:30). China: Type A/C/I 220V 50Hz (CST UTC+8). Brazil: Type C/N 127/220V 60Hz. ISO currencies: USD, EUR, GBP, JPY, CAD, AUD, CHF, CNY, INR, MXN, BRL, KRW, SEK, SGD.",
    "[Math | Calculus, Linear Algebra & Series] d/dx(x^n)=n*x^(n-1); d/dx(e^x)=e^x; d/dx(ln x)=1/x; d/dx(sin x)=cos x; d/dx(cos x)=-sin x; d/dx(tan x)=sec^2 x; d/dx(arctan x)=1/(1+x^2). Product: (uv)'=u'v+uv'. Quotient: (u/v)'=(u'v-uv')/v^2. Integration by parts: int u dv = uv - int v du. Taylor e^x=sum x^n/n!; sin x=sum (-1)^n x^(2n+1)/(2n+1)!; cos x=sum (-1)^n x^(2n)/(2n)!. Linear Algebra: det([[a,b],[c,d]])=ad-bc; ||Ax||_2 <= sigma_max(A)||x||_2; SVD A=U*Sigma*V^T; Eigen Av=lambda*v; Cosine sim = (a.b)/(||a||||b||).",
    "[Math | Probability & Statistics Reference] Bayes: P(A|B)=P(B|A)P(A)/P(B). Normal N(mu,sigma^2): pdf exp(-(x-mu)^2/(2sigma^2))/(sigma*sqrt(2pi)), 68-95-99.7 rule. Binomial(n,p): mean=np, var=np(1-p). Poisson(lambda): P(k)=e^-lambda lambda^k / k!, mean=var=lambda. Exponential(lambda): mean=1/lambda, var=1/lambda^2, memoryless. Uniform(a,b): mean=(a+b)/2, var=(b-a)^2/12. Sample variance s^2 = sum(x_i-xbar)^2/(n-1). Standard error SE = s/sqrt(n). 95% CI approx xbar +/- 1.96*SE. z=(x-mu)/sigma. KL(P||Q)=sum P(x) log(P(x)/Q(x)).",
    "[Electronics | Formulas & Resistor Color Codes] Ohm's law: V=I*R. Power: P=V*I=I^2*R=V^2/R. Series R: R1+R2; Parallel R: 1/(1/R1+1/R2). Voltage divider: Vout=Vin*R2/(R1+R2). Kirchhoff KCL: sum I_in=sum I_out; KVL: sum V=0. RC time constant tau=R*C; cutoff f_c=1/(2*pi*R*C). Reactance: X_C=1/(2*pi*f*C), X_L=2*pi*f*L. Resonant f0=1/(2*pi*sqrt(L*C)). Resistor colors (digit, multiplier): Black 0(x1), Brown 1(x10), Red 2(x100), Orange 3(x1k), Yellow 4(x10k), Green 5(x100k), Blue 6(x1M), Violet 7(x10M), Grey 8, White 9, Gold(x0.1, +-5%), Silver(x0.01, +-10%), Brown tol +-1%.",
    "[Electronics | Common Pinouts & Bus Specs] UART: TX->RX, RX->TX, GND (async, 9600/115200 8N1). I2C: SDA/SCL open-drain w/ 4.7k pull-ups, 7-bit addr, 100kHz std / 400kHz fast. SPI: MOSI, MISO, SCLK, CS (active low, full-duplex, CPOL/CPHA modes 0-3). USB 2.0: 5V(red), D-(white), D+(green), GND(black), 480 Mbps. Raspberry Pi 40-pin (3.3V logic!): Pin1 3V3, Pin2/4 5V, Pin6/9/14/20/25/30/34/39 GND, Pin3/5 I2C1(GPIO2/3), Pin8/10 UART(GPIO14/15), Pin19/21/23/24/26 SPI0(GPIO10/9/11/8/7). Arduino Uno (5V logic): D0/D1 UART, D3/5/6/9/10/11 PWM, D10-D13 SPI, A4/A5 I2C. ESP32 (3.3V logic): default I2C GPIO21(SDA)/22(SCL), VSPI GPIO23(MOSI)/19(MISO)/18(CLK)/5(CS), strapping pins GPIO0/2/12/15.",
    "[Cooking | USDA Safe Internal Temps & Baking Ratios] Safe min internal temps: Poultry (chicken/turkey/duck) 165F (74C); Ground meat (beef/pork/lamb) 160F (71C); Whole cuts beef/pork/veal/lamb 145F (63C) + 3 min rest; Fish/shellfish 145F (63C); Egg dishes/leftovers/casseroles 165F (74C). Baking ratios (by weight!): Bread 5 flour:3 water (+2% salt, ~1-2% yeast); Pasta 3 flour:2 egg; Biscuit 3 flour:1 fat:2 liquid; Muffin 2 flour:2 liquid:1 egg:1 fat; Pancake 2 flour:2 liquid:1 egg:0.5 fat; Cookie 3 flour:2 fat:1 sugar; Pie dough 3 flour:2 fat:1 water; Vinaigrette 3 oil:1 acid.",
    "[Cooking | Common Ingredient Substitutions] 1 cup buttermilk = 1 cup milk + 1 tbsp lemon juice or vinegar (rest 5 min). 1 tsp baking powder = 1/4 tsp baking soda + 1/2 tsp cream of tartar. 1 cup cake flour = 1 cup all-purpose minus 2 tbsp + 2 tbsp cornstarch. 1 tbsp cornstarch thickener = 2 tbsp all-purpose flour. 1 cup brown sugar = 1 cup white sugar + 1-2 tbsp molasses. 1 clove garlic = 1/8 tsp garlic powder. 1 tbsp fresh herbs = 1 tsp dried herbs. 1 egg (baking binder) = 1 tbsp ground flaxseed + 3 tbsp water (rest 5 min).",
    "[Finance | Core Formulas & Personal Finance Basics] Compound interest: A = P*(1 + r/n)^(n*t). Continuous: A = P*e^(r*t). Rule of 72: years to double approx 72 / (annual % rate). Mortgage/loan monthly payment: M = P * [r(1+r)^n] / [(1+r)^n - 1] where r = annual_rate/12, n = years*12. APY = (1 + r/n)^n - 1. Present value: PV = FV / (1+r)^t. Emergency fund guideline: 3-6 months essential expenses. 50/30/20 budget heuristic: 50% needs, 30% wants, 20% savings/debt payoff.",
    "[Legal | Open-Source & Content License Summaries (Not Legal Advice)] MIT: permissive; use/modify/sell/sublicense with copyright + license notice; no warranty. BSD-2/3-Clause: permissive; BSD-3 adds no-endorsement clause. Apache-2.0: permissive + explicit patent grant + state changes + NOTICE preservation. ISC: equivalent to simplified MIT. GPL-3.0: strong copyleft; distributed derivatives must release source under GPL-3.0 + patent grant. LGPL-3.0: weak copyleft (dynamic linking friendly). MPL-2.0: file-level copyleft. CC-BY-4.0: share/adapt with attribution. CC-BY-SA-4.0: attribution + share-alike. CC0: public-domain dedication.",
    "[Health | Informational First-Aid & Normal Adult Lab Ranges] Disclaimer: informational reference only, not medical advice; call emergency services for severe symptoms. Adult CPR (unresponsive, not breathing normally): call 911, push hard & fast center of chest at 100-120/min, depth ~2 in (5 cm). Stroke FAST: Face drooping, Arm weakness, Speech difficulty, Time to call 911. Minor burn: cool running water 10-20 min (no ice/butter). Typical adult reference ranges (vary by lab): Resting HR 60-100 bpm; BP normal <120/80 mmHg; Fasting glucose 70-99 mg/dL; HbA1c <5.7%; SpO2 95-100%; Temp 36.1-37.2 C (97-99 F); Sodium 135-145 mEq/L; Potassium 3.5-5.0 mEq/L; Creatinine ~0.7-1.3 mg/dL (M) / 0.6-1.1 (F); WBC 4.5-11.0 x10^9/L.",
]


def build_periodic_table_passages() -> List[str]:
    out: List[str] = []
    for i in range(0, len(PERIODIC_ELEMENTS), 10):
        chunk = PERIODIC_ELEMENTS[i : i + 10]
        rows = "; ".join(f"{z} {sym} {name} (mass={m}, {cat})" for z, sym, name, m, cat in chunk)
        z0, z1 = chunk[0][0], chunk[-1][0]
        out.append(f"[Chemistry | Periodic Table Z={z0}-{z1}] {rows}.")
    return out


STDLIB_EXAMPLES: Dict[str, str] = {
    "os": "os.makedirs('out', exist_ok=True); val = os.environ.get('PATH', ''); entries = os.listdir('.')",
    "sys": "sys.stderr.write('err\\n'); args = sys.argv[1:]; sys.exit(0)",
    "re": "m = re.search(r'(\\d+)-(\\w+)', text); out = re.sub(r'\\s+', ' ', text.strip())",
    "json": "data = json.loads(raw); txt = json.dumps({'ok': True, 'n': 3}, indent=2, ensure_ascii=False)",
    "pathlib": "p = Path('src') / 'app.py'; txt = p.read_text(encoding='utf-8'); files = sorted(Path('.').rglob('*.c'))",
    "itertools": "list(itertools.islice(itertools.count(1), 5)); list(itertools.chain.from_iterable([[1,2],[3]]))",
    "functools": "@functools.lru_cache(maxsize=128) def fib(n): return n if n<2 else fib(n-1)+fib(n-2)",
    "collections": "cnt = collections.Counter(words); grp = collections.defaultdict(list); dq = collections.deque(maxlen=8)",
    "datetime": "now = datetime.datetime.now(datetime.timezone.utc); dt = datetime.datetime.fromisoformat('2026-01-15')",
    "math": "math.hypot(3, 4); math.isclose(0.1+0.2, 0.3); math.comb(10, 3); math.ceil(2.1)",
    "fractions": "f = fractions.Fraction(3, 4) + fractions.Fraction(1, 6); f.numerator, f.denominator",
    "decimal": "d = decimal.Decimal('0.1') + decimal.Decimal('0.2'); d.quantize(decimal.Decimal('0.01'))",
    "hashlib": "h = hashlib.sha256(b'hello').hexdigest(); h2 = hashlib.sha256(path.read_bytes()).hexdigest()",
    "subprocess": "r = subprocess.run(['ls', '-l'], capture_output=True, text=True, check=True); print(r.stdout)",
    "sqlite3": "con = sqlite3.connect('app.db'); con.execute('CREATE TABLE IF NOT EXISTS t(id INT PRIMARY KEY, v TEXT)'); con.commit()",
    "argparse": "p = argparse.ArgumentParser(description='Tool'); p.add_argument('path'); p.add_argument('-n', '--count', type=int, default=1); p.add_argument('--verbose', action='store_true'); args = p.parse_args()",
    "csv": "rows = list(csv.DictReader(open('in.csv', newline='', encoding='utf-8'))); w = csv.writer(f); w.writerow(['a','b'])",
    "struct": "buf = struct.pack('<IH', 42, 7); val, tag = struct.unpack('<IH', buf)",
    "socket": "with socket.create_connection(('example.com', 80), timeout=5) as s: s.sendall(b'HEAD / HTTP/1.0\\r\\n\\r\\n')",
    "threading": "lock = threading.Lock(); t = threading.Thread(target=fn, args=(1,)); t.start(); t.join()",
    "asyncio": "async def main(): res = await asyncio.gather(task1(), task2()); asyncio.run(main())",
    "dataclasses": "@dataclasses.dataclass(frozen=True) class Point: x: float; y: float = 0.0",
    "typing": "def parse(items: list[str], cfg: dict[str, int] | None = None) -> tuple[int, str]: ...",
    "heapq": "h = []; heapq.heappush(h, (priority, item)); p, item = heapq.heappop(h); heapq.nlargest(5, nums)",
    "bisect": "idx = bisect.bisect_left(sorted_xs, target); bisect.insort(sorted_xs, val)",
    "statistics": "statistics.mean(xs); statistics.median(xs); statistics.pstdev(xs); statistics.quantiles(xs, n=4)",
    "random": "rng = random.Random(42); rng.randint(1, 6); rng.choice(items); rng.shuffle(items)",
    "tempfile": "with tempfile.TemporaryDirectory() as d: p = Path(d) / 'tmp.txt'; p.write_text('ok')",
    "shutil": "shutil.copy2(src, dst); shutil.rmtree(tmp_dir, ignore_errors=True); shutil.which('gcc')",
    "glob": "paths = sorted(glob.glob('src/**/*.c', recursive=True))",
}


def build_python_stdlib_passages() -> List[str]:
    mods = [
        "os", "sys", "re", "json", "pathlib", "itertools", "functools", "collections",
        "datetime", "math", "fractions", "decimal", "hashlib", "subprocess", "sqlite3",
        "argparse", "csv", "struct", "socket", "threading", "asyncio", "dataclasses",
        "typing", "heapq", "bisect", "statistics", "random", "tempfile", "shutil", "glob",
    ]
    out: List[str] = []
    for mname in mods:
        try:
            mod = importlib.import_module(mname)
        except Exception:
            continue
        doc = (inspect.getdoc(mod) or "").strip().splitlines()
        summary = " ".join(doc[:4])[:280]
        pub = [a for a in dir(mod) if not a.startswith("_")][:40]
        ex = STDLIB_EXAMPLES.get(mname, "")
        card = f"[Python Stdlib | {mname}] {summary} | Key symbols: {', '.join(pub)}."
        if ex:
            card += f" | Example: {ex}"
        out.append(card)
    return out


def extract_peps_passages(max_passages: int = 350) -> List[str]:
    out: List[str] = []
    for p in sorted(RAW_S23.glob("cp_python_enhancement_proposals_*")):
        if len(out) >= max_passages:
            break
        try:
            f = gzip.open(p, "rt", encoding="utf-8", errors="ignore") if p.suffix == ".gz" else p.open("r", encoding="utf-8", errors="ignore")
            with f:
                for line in f:
                    if len(out) >= max_passages:
                        break
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    txt = str(row.get("text") or "").strip()
                    if len(txt) < 120:
                        continue
                    title_m = re.search(r"Title:\s*(.+)", txt)
                    pep_m = re.search(r"PEP:\s*(\d+)", txt)
                    tag = f"PEP {pep_m.group(1)}" if pep_m else "PEP"
                    if title_m:
                        tag += f" {title_m.group(1).strip()[:60]}"
                    out.append(f"[Python | {tag}] {txt[:850]}")
        except Exception:
            continue
    return out


def build_rag_cli_dev() -> Dict[str, object]:
    out_p = DATA_DIR / "rag_cli_dev.txt"
    passages: List[str] = list(CLI_DEV_SHEETS)
    passages.extend(build_python_stdlib_passages())
    passages.extend(extract_peps_passages(max_passages=300))

    # Local WSL2 Linux man pages (sections 1, 2, 3, 5)
    priority_prefixes = (
        "git", "ssh", "scp", "sftp", "awk", "gawk", "sed", "grep", "egrep", "fgrep",
        "tar", "find", "xargs", "rsync", "curl", "wget", "jq", "sqlite", "systemctl",
        "journalctl", "cron", "regex", "bash", "sh", "zsh", "python", "gcc", "g++",
        "clang", "make", "cmake", "ld", "nm", "objdump", "strace", "lsof", "ps", "top",
        "kill", "df", "du", "ls", "cp", "mv", "rm", "chmod", "chown", "ln", "mount",
        "ip", "ss", "ping", "dig", "nc", "diff", "patch", "sort", "uniq", "cut", "tr",
        "head", "tail", "wc", "tee", "less", "cat", "printf", "malloc", "calloc",
        "realloc", "free", "memcpy", "memmove", "memset", "strlen", "strcmp", "strncmp",
        "strstr", "snprintf", "fopen", "fread", "fwrite", "open", "read", "write",
        "close", "mmap", "munmap", "fork", "exec", "wait", "pthread", "socket", "bind",
        "listen", "accept", "connect", "poll", "epoll", "clock_gettime", "fstab",
        "crontab", "sshd_config", "ssh_config", "hosts", "resolv.conf", "passwd", "systemd",
    )
    man_target_bytes = int(3.8 * MB)
    man_bytes = 0
    seen_names: Set[str] = set()
    all_man: List[Path] = []
    for sec in ("man1", "man5", "man2", "man3"):
        d = Path(f"/usr/share/man/{sec}")
        if d.is_dir():
            files = sorted(d.glob("*.gz"))
            prio = [f for f in files if any(f.name.startswith(pre) for pre in priority_prefixes)]
            rest = [f for f in files if f not in prio]
            all_man.extend(prio)
            all_man.extend(rest[:600])

    for mp in all_man:
        if man_bytes >= man_target_bytes:
            break
        stem = mp.name.split(".")[0]
        key = f"{mp.parent.name}/{stem}"
        if key in seen_names:
            continue
        p = parse_man_gz(mp)
        if p:
            seen_names.add(key)
            passages.append(p)
            man_bytes += len(p.encode("utf-8", errors="ignore")) + 2

    return write_pack(out_p, passages)


def try_fetch_wordnet_dict(max_entries: int = 8000) -> List[str]:
    """Optional concise English dictionary entries from public-domain/CC WordNet/Webster mirror."""
    cache = DATA_DIR / "tmp_dict_simple.json"
    url = "https://raw.githubusercontent.com/matthewreagan/WebstersEnglishDictionary/master/dictionary_compact.json"
    if not cache.exists():
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "shale-rag/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) > 100_000:
                cache.write_bytes(data)
        except Exception as e:
            log(f"  [SKIP] Dictionary fetch unavailable ({e}); keeping built-in Almanac tables.")
            return []
    try:
        obj = json.loads(cache.read_text(encoding="utf-8", errors="ignore"))
        out: List[str] = []
        # Favor common shorter everyday/academic headwords (deterministic stride for coverage)
        keys = sorted(k for k in obj.keys() if 3 <= len(k) <= 18 and k.isalpha())
        stride = max(1, len(keys) // max_entries)
        for k in keys[::stride][:max_entries]:
            defn = WS_RE.sub(" ", str(obj[k]).strip())[:240]
            if defn:
                out.append(f"[Dictionary | {k}] {k}: {defn}")
        try:
            cache.unlink()
        except OSError:
            pass
        log(f"  [DICT] Added {len(out)} concise English dictionary entries (public-domain Webster's 1913)")
        return out
    except Exception as e:
        log(f"  [SKIP] Dictionary parse error: {e}")
        return []


def build_rag_reference_almanac() -> Dict[str, object]:
    out_p = DATA_DIR / "rag_reference_almanac.txt"
    passages: List[str] = list(ALMANAC_SHEETS)
    passages.extend(build_periodic_table_passages())
    passages.extend(try_fetch_wordnet_dict(max_entries=10000))
    return write_pack(out_p, passages)


def _split_file_ranges(path: Path, n_chunks: int) -> List[Tuple[int, int]]:
    """Split file into n_chunks byte ranges aligned strictly to \\n\\n boundaries."""
    sz = path.stat().st_size
    if sz <= 0:
        return []
    n_chunks = max(1, n_chunks)
    if n_chunks == 1:
        return [(0, sz)]
    step = sz // n_chunks
    cuts: List[int] = [0]
    with path.open("rb") as f:
        for i in range(1, n_chunks):
            pos = i * step
            if pos <= cuts[-1]:
                continue
            f.seek(pos)
            tail = b""
            found = -1
            cur = pos
            while cur < sz and (cur - pos) < 4 * MB:
                buf = f.read(min(64 * 1024, sz - cur))
                if not buf:
                    break
                blob = tail + buf
                base = cur - len(tail)
                idx_lf = blob.find(b"\n\n")
                idx_crlf = blob.find(b"\r\n\r\n")
                if idx_lf >= 0 and (idx_crlf < 0 or idx_lf < idx_crlf):
                    found = base + idx_lf + 2
                    break
                if idx_crlf >= 0:
                    found = base + idx_crlf + 4
                    break
                tail = blob[-4:]
                cur += len(buf)
            if found > cuts[-1] and found < sz:
                cuts.append(found)
    cuts.append(sz)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]


_MINE_CTX: Dict[str, object] = {}


def _mine_domain_range(rng_pair: Tuple[int, int]) -> List[Tuple[int, str]]:
    start, end = rng_pair
    path = _MINE_CTX["path"]
    tag = str(_MINE_CTX["tag"])
    filter_re = _MINE_CTX["filter_re"]
    skip_re = _MINE_CTX["skip_re"]
    max_chars = int(_MINE_CTX["max_chars"])  # type: ignore[arg-type]
    stride_skip = int(_MINE_CTX["stride_skip"])  # type: ignore[arg-type]
    assert isinstance(path, Path)

    with path.open("rb") as f:
        f.seek(start)
        raw = f.read(end - start).decode("utf-8", errors="ignore")

    items: List[Tuple[int, str]] = []
    seen_local: Set[int] = set()
    idx = 0
    for part in re.split(r"\r?\n\r?\n", raw):
        blk = part.strip()
        if not blk:
            continue
        idx += 1
        if stride_skip and (idx % (stride_skip + 1)) != 0:
            continue
        if len(blk) < 120:
            continue
        if skip_re and skip_re.search(blk[:400]):  # type: ignore[union-attr]
            continue
        if filter_re and not filter_re.search(blk[:600]):  # type: ignore[union-attr]
            continue
        lead = clean_passage(blk, max_chars=max_chars)
        h = hash(lead[:120].lower())
        if h in seen_local:
            continue
        seen_local.add(h)
        items.append((h, f"[{tag}] {lead}"))
    return items


def mine_text_domain(path: Path, tag: str, target_bytes: int, filter_re: Optional[re.Pattern[str]] = None,
                     skip_re: Optional[re.Pattern[str]] = None, max_chars: int = 700,
                     stride_skip: int = 0) -> List[str]:
    if not path.exists() or target_bytes <= 0:
        return []
    out: List[str] = []
    got = 0
    seen: Set[int] = set()

    fsize = path.stat().st_size
    n_workers = min(8, os.cpu_count() or 4)
    use_fork = fsize >= 32 * MB and n_workers > 1 and ("fork" in multiprocessing.get_all_start_methods())
    if use_fork:
        ranges = _split_file_ranges(path, n_workers * 2)
        global _MINE_CTX
        _MINE_CTX = {
            "path": path,
            "tag": tag,
            "filter_re": filter_re,
            "skip_re": skip_re,
            "max_chars": max_chars,
            "stride_skip": stride_skip,
        }
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=multiprocessing.get_context("fork"),
            ) as ex:
                results = list(ex.map(_mine_domain_range, ranges))
        finally:
            _MINE_CTX = {}
        for chunk_items in results:
            if got >= target_bytes:
                break
            for h, rec in chunk_items:
                if h in seen:
                    continue
                seen.add(h)
                out.append(rec)
                got += len(rec.encode("utf-8", errors="ignore")) + 2
                if got >= target_bytes:
                    break
        return out

    cur: List[str] = []
    idx = 0
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line == "\n" and cur:
                blk = "".join(cur).strip()
                cur = []
                idx += 1
                if stride_skip and (idx % (stride_skip + 1)) != 0:
                    continue
                if len(blk) < 120:
                    continue
                if skip_re and skip_re.search(blk[:400]):
                    continue
                if filter_re and not filter_re.search(blk[:600]):
                    continue
                lead = clean_passage(blk, max_chars=max_chars)
                h = hash(lead[:120].lower())
                if h in seen:
                    continue
                seen.add(h)
                rec = f"[{tag}] {lead}"
                out.append(rec)
                got += len(rec.encode("utf-8", errors="ignore")) + 2
                if got >= target_bytes:
                    break
            else:
                cur.append(line)
    return out


def build_rag_everyday_extended() -> Dict[str, object]:
    out_p = DATA_DIR / "rag_everyday_extended.txt"
    passages: List[str] = []

    # 1. Practical DIY / Cooking / Repair / Gardening / Pets / Finance / Electronics SE
    se_re = re.compile(
        r"\b(recipe|bake|simmer|oven|substitute|woodworking|drywall|circuit breaker|plumbing|"
        r"bicycle|derailleur|chain|brake pad|spark plug|oil change|coolant|tire|soil|compost|"
        r"pruning|dog|cat|veterinar|camping|knot|tent|mortgage|compound interest|amortiz|"
        r"resistor|capacitor|mosfet|op-amp|arduino|raspberry pi|esp32|gpio|i2c|spi|uart|soldering)\b",
        re.IGNORECASE,
    )
    passages.extend(mine_text_domain(DOM_DIR / "03_stackexchange.txt", "SE-Practical", int(1.3 * MB), filter_re=se_re, max_chars=650))

    # 2. Foodista / everyday how-to / travel
    food_re = re.compile(r"\b(ingredients|preheat|tablespoon|teaspoon|cups?|minutes|bake|saute|simmer|how to|step 1|tip:|travel|transit|airport|visa)\b", re.IGNORECASE)
    passages.extend(mine_text_domain(DOM_DIR / "09_everyday_howto.txt", "Everyday-HowTo", int(1.2 * MB), filter_re=food_re, max_chars=650, stride_skip=2))

    # 3. Health / Biology / Anatomy / OER science summaries
    bio_re = re.compile(r"\b(cell|dna|rna|protein|enzyme|artery|vein|muscle|bone|neuron|hormone|vitamin|vaccine|infection|blood pressure|glucose|metabolism|ecosystem|photosynthesis|immune)\b", re.IGNORECASE)
    passages.extend(mine_text_domain(DOM_DIR / "05_textbooks_oer.txt", "OER-BioHealth", int(0.8 * MB), filter_re=bio_re, max_chars=650, stride_skip=3))
    passages.extend(mine_text_domain(DOM_DIR / "11_commonsense_science_howto.txt", "PubMed-OER", int(0.6 * MB), filter_re=bio_re, max_chars=650, stride_skip=5))

    return write_pack(out_p, passages)


_WIKI_SKIP_PREFIXES = (
    "list of ", "index of ", "outline of ", "timeline of ",
    "category:", "template:", "wikipedia:", "portal:", "file:", "help:",
)
_DISAMBIG_RE = re.compile(r"\b(may refer to|can refer to|commonly refers to):\s*$", re.IGNORECASE)
_EMPTY_PAREN_RE = re.compile(r"\(\s*[,;]?\s*\)")


def _clean_wiki_lead(title: str, raw_text: str, max_chars: int = 1050) -> Optional[str]:
    t = (title or "").strip().replace("<|endoftext|>", "")
    if not t or len(t) < 2:
        return None
    tl = t.lower()
    if tl.startswith(_WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
        return None
    txt = (raw_text or "").replace("\r", "").replace("<|endoftext|>", "").strip()
    if not txt:
        return None
    # Keep only lead before first section header
    m_sec = re.search(r"\n==+", txt)
    if m_sec:
        txt = txt[: m_sec.start()].strip()
    paras = [p.strip() for p in re.split(r"\n{2,}", txt) if p.strip()]
    if not paras:
        return None
    lead = " ".join(paras[:3])
    lead = WS_RE.sub(" ", _EMPTY_PAREN_RE.sub("", lead)).strip()
    lead = lead.replace(" ,", ",").replace(" .", ".")
    if len(lead) < 90:
        return None
    if GEO_STUB_RE.search(lead[:320]) or _DISAMBIG_RE.search(lead[:240]):
        return None
    if "may refer to:" in lead[:260].lower() or "can refer to:" in lead[:260].lower():
        return None
    if len(lead) > max_chars:
        cut = lead.rfind(". ", 0, max_chars)
        lead = lead[: cut + 1] if cut >= max_chars // 2 else lead[:max_chars]
    return f"[Wiki | {t}] {lead.strip()}"


def _wiki_api_json(params: Dict[str, str], timeout: int = 20) -> Optional[Dict[str, object]]:
    qs = urllib.parse.urlencode({**params, "format": "json"})
    url = f"https://en.wikipedia.org/w/api.php?{qs}"
    for attempt in range(3):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ShaleRAGBuilder/1.0 (https://github.com/rkalz/shale; educational offline RAG)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return None


def _fetch_wiki_vital_leads(cache_path: Path) -> List[Tuple[str, str]]:
    """Tier 1: Official English Wikipedia CC-BY-SA Vital Articles + Core Tech/CS/Science leads."""
    if cache_path.exists() and cache_path.stat().st_size > 100_000:
        out: List[Tuple[str, str]] = []
        with cache_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    ti, tx = str(row.get("title", "")).strip(), str(row.get("extract", "")).strip()
                    if ti and tx:
                        out.append((ti, tx))
                except Exception:
                    continue
        if out:
            log(f"  [WIKI-T1] Loaded {len(out):,} cached vital leads from {cache_path.name}")
            return out

    vital_pages = [
        "Wikipedia:Vital articles/Level 3",
        "Wikipedia:Vital articles/Level 4/Technology",
        "Wikipedia:Vital articles/Level 4/Physical sciences",
        "Wikipedia:Vital articles/Level 4/Biology and health sciences",
        "Wikipedia:Vital articles/Level 4/Everyday life",
        "Wikipedia:Vital articles/Level 4/Arts",
        "Wikipedia:Vital articles/Level 4/Geography",
        "Wikipedia:Vital articles/Level 4/Mathematics",
        "Wikipedia:Vital articles/Level 4/History",
        "Wikipedia:Vital articles/Level 4/People",
        "Wikipedia:Vital articles/Level 4/Philosophy and religion",
        "Wikipedia:Vital articles/Level 4/Society and social sciences",
    ]
    titles_set: Set[str] = set()
    for page in vital_pages:
        plcont: Optional[str] = None
        while True:
            params: Dict[str, str] = {
                "action": "query",
                "titles": page,
                "prop": "links",
                "plnamespace": "0",
                "pllimit": "500",
            }
            if plcont:
                params["plcontinue"] = plcont
            data = _wiki_api_json(params, timeout=20)
            if not data:
                break
            pages = (data.get("query") or {}).get("pages") or {}  # type: ignore[union-attr]
            for pg in pages.values():  # type: ignore[union-attr]
                for lk in pg.get("links") or []:
                    ti = str(lk.get("title") or "").strip()
                    if ti and not ti.lower().startswith(_WIKI_SKIP_PREFIXES):
                        titles_set.add(ti)
            cont = data.get("continue") or {}
            plcont = cont.get("plcontinue") if isinstance(cont, dict) else None
            if not plcont:
                break

    titles = sorted(titles_set)
    log(f"  [WIKI-T1] Discovered {len(titles):,} candidate Vital Articles titles via MediaWiki API")
    if not titles:
        return []

    batches = [titles[i : i + 20] for i in range(0, len(titles), 20)]

    def _fetch_batch(bt: List[str]) -> List[Tuple[str, str]]:
        params = {
            "action": "query",
            "prop": "extracts",
            "exintro": "1",
            "explaintext": "1",
            "exlimit": "max",
            "redirects": "1",
            "titles": "|".join(bt),
        }
        data = _wiki_api_json(params, timeout=25)
        if not data:
            return []
        pages = (data.get("query") or {}).get("pages") or {}  # type: ignore[union-attr]
        res: List[Tuple[str, str]] = []
        for pg in pages.values():  # type: ignore[union-attr]
            if not isinstance(pg, dict) or "missing" in pg:
                continue
            ti = str(pg.get("title") or "").strip()
            ex = str(pg.get("extract") or "").strip()
            if ti and ex:
                res.append((ti, ex))
        return res

    results: List[Tuple[str, str]] = []
    seen_t: Set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for idx_b, chunk in enumerate(ex.map(_fetch_batch, batches)):
            for ti, ext in chunk:
                tl = ti.lower()
                if tl not in seen_t:
                    seen_t.add(tl)
                    results.append((ti, ext))
            if (idx_b + 1) % 50 == 0:
                log(f"  [WIKI-T1] Fetched {idx_b + 1}/{len(batches)} batches ({len(results):,} leads)")

    if results:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".jsonl.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for ti, ext in results:
                f.write(json.dumps({"title": ti, "extract": ext}, ensure_ascii=False) + "\n")
        tmp.replace(cache_path)
        log(f"  [WIKI-T1] Cached {len(results):,} vital leads -> {cache_path.name}")
    return results


def _extract_enwiki_lead_text(ab: object, sc_raw: object) -> str:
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
        if len(paras) >= 2:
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
                    if len(paras) >= 2:
                        return
        elif isinstance(node, list):
            for item in node:
                _walk(item)
                if len(paras) >= 2:
                    return

    _walk(secs)
    return "\n\n".join(paras) if paras else str(ab or "").strip()


def build_rag_wiki_2026_v2(wiki_mb: float = 0.0) -> Dict[str, object]:
    """Build clean Top ~85K-95K Wikipedia lead-paragraph pack formatted as `[Wiki | <Title>] <lead>`."""
    import heapq
    import pyarrow.parquet as pq  # type: ignore

    _ = wiki_mb  # retained for CLI compatibility
    out_p = DATA_DIR / "rag_wiki_2026.txt"
    seen_titles: Set[str] = set()
    passages: List[str] = []

    # Tier 1: Official English Wikipedia CC-BY-SA Vital + Core CS/Science/Console leads
    t1_cache = RAW_ADDON / "enwiki_vital_leads.jsonl"
    t1_rows = _fetch_wiki_vital_leads(t1_cache)
    t1_kept = 0
    for ti, ex in t1_rows:
        tl = ti.lower()
        if tl in seen_titles:
            continue
        rec = _clean_wiki_lead(ti, ex, max_chars=1050)
        if rec:
            seen_titles.add(tl)
            passages.append(rec)
            t1_kept += 1
    log(f"  [WIKI] Tier 1 kept: {t1_kept:,} vital English Wikipedia leads")

    # Tier 2: Top 40,000 full-English Wikipedia leads from local enwiki26_*.parquet (ranked by length)
    t2_cap = 40_000
    t2_heap: List[Tuple[int, str, str]] = []
    t2_seen: Set[str] = set()
    en_shards = sorted((V7_DIR / "raw").glob("enwiki26_*.parquet"))
    for sp in en_shards:
        try:
            pf = pq.ParquetFile(str(sp))
            avail = set(pf.schema_arrow.names)
            title_col = "name" if "name" in avail else ("title" if "title" in avail else "")
            if not title_col:
                continue
            cols = [title_col]
            if "abstract" in avail:
                cols.append("abstract")
            if "sections" in avail:
                cols.append("sections")
            if "number_of_characters" in avail:
                cols.append("number_of_characters")
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=cols)
                names = tbl.column(title_col).to_pylist()
                abs_l = tbl.column("abstract").to_pylist() if "abstract" in cols else [""] * len(names)
                sec_l = tbl.column("sections").to_pylist() if "sections" in cols else [None] * len(names)
                nc_l = tbl.column("number_of_characters").to_pylist() if "number_of_characters" in cols else [0] * len(names)
                for nm, ab, sc, nc in zip(names, abs_l, sec_l, nc_l):
                    ti = str(nm or "").strip()
                    if not ti:
                        continue
                    tl = ti.lower()
                    if tl in seen_titles or tl in t2_seen:
                        continue
                    if tl.startswith(_WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                        continue
                    score = int(nc) if isinstance(nc, (int, float)) and nc > 0 else 0
                    # Fast reject short rows once heap is full
                    if len(t2_heap) >= t2_cap and score > 0 and score <= t2_heap[0][0]:
                        continue
                    lead_raw = _extract_enwiki_lead_text(ab, sc)
                    if score <= 0:
                        score = len(lead_raw)
                    if len(t2_heap) >= t2_cap and score <= t2_heap[0][0]:
                        continue
                    rec = _clean_wiki_lead(ti, lead_raw, max_chars=1050)
                    if not rec:
                        continue
                    t2_seen.add(tl)
                    if len(t2_heap) < t2_cap:
                        heapq.heappush(t2_heap, (score, tl, rec))
                    else:
                        heapq.heapreplace(t2_heap, (score, tl, rec))
        except Exception as e:
            log(f"  [WIKI-T2] Skipping {sp.name}: {e}")
    t2_heap.sort(key=lambda x: -x[0])
    for _, tl, rec in t2_heap:
        if tl not in seen_titles:
            seen_titles.add(tl)
            passages.append(rec)
    log(f"  [WIKI] Tier 2 kept: {len(t2_heap):,} enwiki26 leads")

    # Tier 3: Top 55,000 Simple English Wikipedia leads from local wiki_simple.parquet (ranked by text len)
    t3_cap = 55_000
    t3_heap: List[Tuple[int, str, str]] = []
    t3_seen: Set[str] = set()
    ws_path = RAW_ADDON / "wiki_simple.parquet"
    if ws_path.exists():
        pf = pq.ParquetFile(str(ws_path))
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["title", "text"])
            titles = tbl.column("title").to_pylist()
            texts = tbl.column("text").to_pylist()
            for ti_raw, tx_raw in zip(titles, texts):
                ti = str(ti_raw or "").strip()
                tx = str(tx_raw or "").strip()
                if not ti or not tx:
                    continue
                tl = ti.lower()
                if tl in seen_titles or tl in t3_seen:
                    continue
                if tl.startswith(_WIKI_SKIP_PREFIXES) or "(disambiguation)" in tl:
                    continue
                score = len(tx)
                if len(t3_heap) >= t3_cap and score <= t3_heap[0][0]:
                    continue
                rec = _clean_wiki_lead(ti, tx, max_chars=1050)
                if not rec:
                    continue
                t3_seen.add(tl)
                if len(t3_heap) < t3_cap:
                    heapq.heappush(t3_heap, (score, tl, rec))
                else:
                    heapq.heapreplace(t3_heap, (score, tl, rec))
    t3_heap.sort(key=lambda x: -x[0])
    for _, tl, rec in t3_heap:
        if tl not in seen_titles:
            seen_titles.add(tl)
            passages.append(rec)
    log(f"  [WIKI] Tier 3 kept: {len(t3_heap):,} Simple English Wikipedia leads")

    return write_pack(out_p, passages)


def build_silrag_index(shale_bin: str, in_paths: List[Path], out_path: Path) -> Dict[str, object]:
    import subprocess
    src_arg = ",".join(str(p) for p in in_paths if p.exists())
    if not src_arg:
        raise RuntimeError(f"No existing input packs for {out_path}")
    t0 = time.time()
    proc = subprocess.run(
        [shale_bin, "--build-rag-index", src_arg, str(out_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"--build-rag-index failed (rc={proc.returncode}):\n{proc.stdout}")
    log(proc.stdout.strip())
    info: Dict[str, object] = {
        "file": out_path.name,
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "elapsed_sec": round(dt, 2),
        "sources": [p.name for p in in_paths if p.exists()],
    }
    m = re.search(r"\bdocs=(\d+)\b", proc.stdout)
    if m:
        info["docs"] = int(m.group(1))
    return info


def write_open_rag_attribution(
    out_path: Path,
    open_pack_names: List[str],
    silrag_info: Dict[str, object],
) -> None:
    size_bytes = int(silrag_info.get("bytes", 0))
    size_mb = size_bytes / MB
    docs = silrag_info.get("docs", "unknown")
    sha = silrag_info.get("sha256", "")
    lines = [
        "# Shale Open Redistributable RAG (`rag_open_v7.silrag`) — Attribution & Notices",
        "",
        "This offline BM25 `SILRAG` v1 index bundles only redistributable public-domain, CC0 1.0,",
        "MIT/BSD/Apache-2.0, CC-BY 4.0, CC-BY-SA 4.0, PSF/Linux man-pages, and verbatim IETF RFC",
        "sources. It contains **zero** AI-generated text and **zero** local/third-party blog scrapes.",
        "",
        "## Bundle Details",
        "",
        f"- **File:** `{OPEN_RAG_NAME}`",
        f"- **Documents:** `{docs:,}`" if isinstance(docs, int) else f"- **Documents:** `{docs}`",
        f"- **Size:** `{size_bytes:,}` bytes (`{size_mb:.2f} MB`)",
        f"- **SHA-256:** `{sha}`",
        f"- **Included packs:** `{len(open_pack_names)}`",
        f"- **Generated:** `{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}`",
        "",
        "## Included Packs & Licenses",
        "",
        "| Pack | License | Provenance Summary |",
        "| :--- | :--- | :--- |",
    ]
    for name in open_pack_names:
        lic, desc = PACK_LICENSES.get(name, ("Unlisted", "Verify license before redistribution"))
        lines.append(f"| `{name}` | {lic} | {desc} |")
    lines.extend([
        "",
        "## Excluded Local-Only Packs",
        "",
        "The following local-only packs in `rag_all_v7.silrag` are **strictly excluded** from `rag_open_v7.silrag`:",
        "",
    ])
    for name in sorted(LOCAL_ONLY_PACKS):
        lines.append(f"- `{name}`")
    lines.extend([
        "",
        "## Separated Source-Code Packs",
        "",
        "The following codebase pack is kept out of the general index and bundled in `rag_shale_code_v7.silrag` (alongside `rag_shale_docs.txt`):",
        "",
    ])
    for name in sorted(CODE_ONLY_PACKS):
        lines.append(f"- `{name}`")
    lines.extend([
        "",
        "## Standard Attributions & Notices",
        "",
        "- **Wikipedia (`rag_wiki_2026.txt` & domain articles):** Licensed under **Creative Commons Attribution-ShareAlike 4.0 (CC-BY-SA 4.0)** — <https://creativecommons.org/licenses/by-sa/4.0/>.",
        "- **StackExchange (`rag_code_se.txt`, `rag_everyday_extended.txt`):** User contributions licensed under **CC-BY-SA 4.0** (older revisions **CC-BY-SA 3.0**).",
        "- **OpenStax / OER (`rag_stem_oer.txt`, `rag_astronomy.txt`, `rag_medicine_biomed.txt`, `rag_econ_finance.txt`):** Licensed under **Creative Commons Attribution 4.0 (CC-BY 4.0)** — <https://openstax.org/>.",
        "- **arXiv API Metadata & Abstracts:** Thank you to arXiv for use of its open access interoperability. arXiv descriptive metadata and abstracts are dedicated to the public domain under **CC0 1.0 Universal**.",
        "- **IETF RFCs (`rag_ietf_rfcs.txt`):** Verbatim unmodified RFC text reproduced under the **IETF Trust Legal Provisions** (<https://trustee.ietf.org/license-info/>).",
        "- **U.S. Government Works (`rag_us_law.txt`, NASA, NIST, NOAA/NWS, NIH/MedlinePlus, HUD PD&R, BJS, FBI, USSC, Federal Reserve, CBO):** Public domain works of the United States Government (17 U.S.C. § 105).",
        "- **Strong Towns (`rag_zoning_construction.txt`):** Journal essays licensed under **CC-BY-SA 4.0** (<https://creativecommons.org/licenses/by-sa/4.0/>).",
        "- **Shale Docs & Code (`rag_shale_docs.txt`, `rag_shale_codebase.txt`):** MIT License.",
        "",
        "## Informational-Only Disclaimer",
        "",
        "Medical, biomedical, health, and legal reference passages are provided for general educational",
        "and informational lookup only and do **not** constitute medical, clinical, or legal advice.",
        "",
    ])
    tmp = out_path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(out_path)
    log(f"[ATTR] Wrote {out_path} ({len(open_pack_names)} packs)")


def _chunk_repo_file(path: Path, rel_path: str, tag: str, max_chars: int = 900, overlap_lines: int = 3) -> List[str]:
    """Split a repo text file into overlapping line-range-tagged passages with single-newline separators."""
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore").replace("\r", "")
    except Exception:
        return []
    lines = raw.split("\n")
    if not any(ln.strip() for ln in lines):
        return []
    passages: List[str] = []
    i = 0
    n = len(lines)
    while i < n:
        cur: List[str] = []
        chars = 0
        j = i
        while j < n:
            ln = lines[j].replace("\t", "    ")
            # Collapse blank lines inside a passage so '\n\n' stays strictly the inter-passage delimiter
            if not ln.strip():
                j += 1
                continue
            if len(ln) > max_chars:
                ln = ln[:max_chars]
            if cur and chars + len(ln) + 1 > max_chars:
                break
            cur.append(ln)
            chars += len(ln) + 1
            j += 1
        if cur:
            body = "\n".join(cur)
            hdr = f"[{tag} | {rel_path}:L{i + 1}-L{j}]"
            passages.append(f"{hdr}\n{body}")
        if j >= n:
            break
        nxt = max(i + 1, j - overlap_lines)
        i = nxt
    return passages


def build_rag_shale_repo(repo_dir: Path) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Index ALL git-tracked Shale Markdown docs and source/build/CI code into two RAG packs."""
    import subprocess
    res = subprocess.run(
        ["git", "-C", str(repo_dir), "ls-files"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True,
    )
    tracked = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    code_exts = {
        ".c", ".h", ".cpp", ".hpp", ".hlsl", ".comp", ".cl", ".wgsl",
        ".py", ".ps1", ".sh", ".ts", ".js", ".html", ".css", ".yml", ".yaml",
    }
    code_names = {"Makefile", "package.json", "tsconfig.json"}

    doc_passages: List[str] = []
    code_passages: List[str] = []
    n_md = 0
    n_code = 0
    for rel in tracked:
        p = repo_dir / rel
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        name = p.name
        if ext == ".md":
            n_md += 1
            doc_passages.extend(_chunk_repo_file(p, rel, "Shale Docs", max_chars=950, overlap_lines=3))
        elif ext in code_exts or name in code_names:
            n_code += 1
            code_passages.extend(_chunk_repo_file(p, rel, "Shale Code", max_chars=900, overlap_lines=3))

    def _write_raw_pack(out_p: Path, items: List[str], label: str) -> Dict[str, object]:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        body = "\n\n".join(items) + ("\n\n" if items else "")
        tmp = out_p.with_suffix(".txt.tmp")
        tmp.write_text(body, encoding="utf-8")
        tmp.replace(out_p)
        info = {
            "file": out_p.name,
            "passages": len(items),
            "bytes": out_p.stat().st_size,
            "sha256": sha256_file(out_p),
        }
        log(f"[PACK] {out_p.name} ({label}): {len(items):,} passages | {info['bytes']/MB:.2f} MB")
        return info

    d_info = _write_raw_pack(DATA_DIR / "rag_shale_docs.txt", doc_passages, f"{n_md} md files")
    c_info = _write_raw_pack(DATA_DIR / "rag_shale_codebase.txt", code_passages, f"{n_code} code files")
    return d_info, c_info


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki-mb", type=float, default=12.0, help="Target size in MB for rag_wiki_2026.txt")
    ap.add_argument("--wiki-only", action="store_true", help="Only rebuild rag_wiki_2026.txt (keep other packs intact)")
    ap.add_argument("--cli-dev-only", action="store_true", help="Only rebuild rag_cli_dev.txt (keep other packs intact)")
    ap.add_argument("--shale-repo-only", action="store_true", help="Only rebuild rag_shale_docs.txt + rag_shale_codebase.txt from git ls-files")
    ap.add_argument("--repo-dir", default="/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale", help="Shale git repo path")
    ap.add_argument("--index-only", action="store_true", help="Only refresh manifest & rebuild .silrag indices without regenerating text packs")
    ap.add_argument("--build-silrag", action="store_true", help="Build rag_wiki_2026.silrag, rag_all_v7.silrag, rag_open_v7.silrag, and rag_shale_code_v7.silrag")
    ap.add_argument("--shale-bin", default="", help="Path to shale binary with --build-rag-index")
    args = ap.parse_args()

    t0 = time.time()
    packs: Dict[str, Dict[str, object]] = {}
    partial = args.wiki_only or args.cli_dev_only or args.index_only or args.shale_repo_only
    if MANIFEST_PATH.exists() and partial:
        try:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(old.get("packs"), dict):
                packs.update(old["packs"])
        except Exception:
            pass

    if not partial:
        packs["rag_cli_dev.txt"] = build_rag_cli_dev()
        packs["rag_reference_almanac.txt"] = build_rag_reference_almanac()
        packs["rag_everyday_extended.txt"] = build_rag_everyday_extended()
    elif args.cli_dev_only:
        packs["rag_cli_dev.txt"] = build_rag_cli_dev()
    if args.wiki_only or not partial:
        packs["rag_wiki_2026.txt"] = build_rag_wiki_2026_v2(args.wiki_mb)
    if args.shale_repo_only or not partial:
        d_info, c_info = build_rag_shale_repo(Path(args.repo_dir))
        packs["rag_shale_docs.txt"] = d_info
        packs["rag_shale_codebase.txt"] = c_info

    # Include metadata for existing untouched packs too (including rag_llm_research.txt & rag_shale_codebase.txt)
    for fn in ("rag_wiki_2026.txt", "rag_cli_dev.txt", "rag_reference_almanac.txt", "rag_everyday_extended.txt",
               "rag_code_se.txt", "rag_stem_oer.txt", "rag_howto.txt", "rag_shale_docs.txt",
               "rag_shale_codebase.txt", "rag_local_custom.txt", "rag_llm_research.txt", "rag_astronomy.txt",
               "rag_ancient_linguistics.txt", "rag_systems_hw_fpga.txt",
               "rag_cpu_isa.txt", "rag_crypto_math.txt", "rag_ietf_rfcs.txt",
               "rag_ethics_philosophy.txt", "rag_literature_poetry.txt",
               "rag_frontier_blogs_local.txt", "rag_us_law.txt",
               "rag_medicine_biomed.txt", "rag_econ_finance.txt",
               "rag_sports.txt", "rag_weather_meteorology.txt",
               "rag_world_religions.txt", "rag_retro_sdks.txt", "rag_zoning_construction.txt", "rag_urban_crime_homelessness.txt"):
        p = DATA_DIR / fn
        if p.exists() and (not partial or fn not in packs or int(packs[fn].get("bytes", -1)) != p.stat().st_size):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            n_docs = len([b for b in txt.split("\n\n") if b.strip()])
            packs[fn] = {
                "file": fn,
                "passages": n_docs,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    silrag_indices: Dict[str, Dict[str, object]] = {}
    if args.build_silrag:
        if not args.shale_bin:
            raise SystemExit("--build-silrag requires --shale-bin")
        ordered_names = sorted(
            [fn for fn in packs.keys() if fn.startswith("rag_") and fn.endswith(".txt") and fn != "rag_wiki.txt" and (DATA_DIR / fn).exists()],
            key=lambda a: (0 if a == "rag_wiki_2026.txt" else 1, a),
        )
        all_paths = [DATA_DIR / fn for fn in ordered_names if fn not in CODE_ONLY_PACKS]
        open_paths = [p for p in all_paths if p.name not in LOCAL_ONLY_PACKS]
        code_paths = [DATA_DIR / fn for fn in ("rag_shale_codebase.txt", "rag_shale_docs.txt") if (DATA_DIR / fn).exists()]
        # Guardrail: ensure zero local-only packs or frontier-blog markers enter rag_open_v7.silrag
        for p in open_paths:
            if p.name in LOCAL_ONLY_PACKS:
                raise RuntimeError(f"Refusing to include local-only pack {p.name} in {OPEN_RAG_NAME}")
            if p.name in CODE_ONLY_PACKS:
                raise RuntimeError(f"Refusing to include code-only pack {p.name} in {OPEN_RAG_NAME}")
            if re.search(r"(?m)^\[Frontier-Blog \| ", p.read_text(encoding="utf-8", errors="ignore")):
                raise RuntimeError(f"Detected local-only [Frontier-Blog | passage inside {p.name}")
        silrag_indices["rag_wiki_2026.silrag"] = build_silrag_index(args.shale_bin, [DATA_DIR / "rag_wiki_2026.txt"], DATA_DIR / "rag_wiki_2026.silrag")
        silrag_indices["rag_all_v7.silrag"] = build_silrag_index(args.shale_bin, all_paths, DATA_DIR / "rag_all_v7.silrag")
        silrag_indices[OPEN_RAG_NAME] = build_silrag_index(args.shale_bin, open_paths, DATA_DIR / OPEN_RAG_NAME)
        if code_paths:
            silrag_indices["rag_shale_code_v7.silrag"] = build_silrag_index(args.shale_bin, code_paths, DATA_DIR / "rag_shale_code_v7.silrag")
        write_open_rag_attribution(OPEN_RAG_ATTRIBUTION, [p.name for p in open_paths], silrag_indices[OPEN_RAG_NAME])

    manifest: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "human-curated / local-system / public-domain / CC-BY-SA; zero AI-generated content",
        "elapsed_sec": round(time.time() - t0, 1),
        "packs": packs,
    }
    if silrag_indices:
        manifest["silrag"] = silrag_indices
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tot_mb = sum(int(v["bytes"]) for v in packs.values()) / MB
    tot_p = sum(int(v["passages"]) for v in packs.values())
    log(f"[DONE] Total RAG library: {len(packs)} packs | {tot_p:,} passages | {tot_mb:.2f} MB in {manifest['elapsed_sec']}s -> {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
