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

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.rag_cli_almanac import (  # noqa: E402, F401
    ALMANAC_SHEETS,
    CLI_DEV_SHEETS,
    PERIODIC_ELEMENTS,
    STDLIB_EXAMPLES,
    TROFF_ESC_RE,
    build_periodic_table_passages,
    build_python_stdlib_passages,
    build_rag_cli_dev,
    build_rag_reference_almanac,
    extract_peps_passages,
    parse_man_gz,
    strip_troff,
    try_fetch_wordnet_dict,
)
from _desktop_lib.rag_mining import (  # noqa: E402, F401
    CODE_ONLY_PACKS,
    DATA_DIR,
    DOM_DIR,
    GEO_STUB_RE,
    LOCAL_ONLY_PACKS,
    MANIFEST_PATH,
    MB,
    OPEN_RAG_ATTRIBUTION,
    OPEN_RAG_NAME,
    PACK_LICENSES,
    RAW_ADDON,
    RAW_S23,
    V7_DIR,
    WS_RE,
    build_rag_everyday_extended,
    clean_passage,
    log,
    mine_text_domain,
    sha256_file,
    write_pack,
)
from _desktop_lib.rag_wiki import (  # noqa: E402, F401
    build_rag_wiki_2026_v2,
)
from _desktop_lib.rag_wiktionary import (  # noqa: E402, F401
    build_rag_wiktionary_idioms,
)


def build_silrag_index(shale_bin: str, in_paths: List[Path], out_path: Path) -> Dict[str, object]:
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
        "- **Wiktionary (`rag_wiktionary_idioms.txt`):** English idioms, proverbs, phrases, and concise dictionary definitions extracted from Wiktionary via Kaikki/wiktextract, licensed under **CC-BY-SA 4.0** — <https://creativecommons.org/licenses/by-sa/4.0/>.",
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--wiki-mb", type=float, default=12.0, help="Target size in MB for rag_wiki_2026.txt")
    ap.add_argument("--t2-cap", type=int, default=800_000, help="Max Tier 2 enwiki26 leads")
    ap.add_argument("--t2c-cap", type=int, default=1_200_000, help="Max Tier 2c wikimedia/wikipedia 20231101.en leads")
    ap.add_argument("--t3-cap", type=int, default=220_000, help="Max Tier 3 Simple English Wikipedia leads")
    ap.add_argument("--sec-cap", type=int, default=80_000, help="Max articles for infobox/key-section enrichment")
    ap.add_argument("--preset", choices=["", "full", "cd", "compact", "tiny"], default="",
                    help="Storage-tier cap preset (full=~2.4GB, cd=~550-600MB, compact=~150-200MB, tiny=~30-50MB)")
    ap.add_argument("--preset-dir", default="",
                    help="Non-destructive output dir for --preset (writes only rag_wiki_<preset>.txt)")
    ap.add_argument("--wiki-only", action="store_true", help="Only rebuild rag_wiki_2026.txt (keep other packs intact)")
    ap.add_argument("--wiktionary-only", action="store_true", help="Only rebuild rag_wiktionary_idioms.txt (keep other packs intact)")
    ap.add_argument("--wiktionary-mb", type=float, default=10.5, help="Target size in MB for rag_wiktionary_idioms.txt")
    ap.add_argument("--cli-dev-only", action="store_true", help="Only rebuild rag_cli_dev.txt (keep other packs intact)")
    ap.add_argument("--shale-repo-only", action="store_true", help="Only rebuild rag_shale_docs.txt + rag_shale_codebase.txt from git ls-files")
    ap.add_argument("--repo-dir", default="/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale", help="Shale git repo path")
    ap.add_argument("--index-only", action="store_true", help="Only refresh manifest & rebuild .silrag indices without regenerating text packs")
    ap.add_argument("--build-silrag", action="store_true", help="Build rag_wiki_2026.silrag, rag_all_v7.silrag, rag_open_v7.silrag, and rag_shale_code_v7.silrag")
    ap.add_argument("--shale-bin", default="", help="Path to shale binary with --build-rag-index")
    args = ap.parse_args()
    presets = {
        "full": (800_000, 1_200_000, 220_000, 80_000),
        "cd": (300_000, 250_000, 150_000, 25_000),
        "compact": (100_000, 50_000, 50_000, 10_000),
        "tiny": (25_000, 0, 25_000, 3_000),
    }
    if args.preset:
        args.t2_cap, args.t2c_cap, args.t3_cap, args.sec_cap = presets[args.preset]
        log(f"[PRESET] {args.preset}: t2={args.t2_cap:,} t2c={args.t2c_cap:,} t3={args.t3_cap:,} sec={args.sec_cap:,}")
        if args.preset_dir:
            pdir = Path(args.preset_dir)
            pdir.mkdir(parents=True, exist_ok=True)
            out_p = pdir / f"rag_wiki_{args.preset}.txt"
            info = build_rag_wiki_2026_v2(
                args.wiki_mb, t2_cap=args.t2_cap, t2c_cap=args.t2c_cap, t3_cap=args.t3_cap,
                sec_article_cap=args.sec_cap, out_path=out_p,
            )
            log(f"[PRESET-DONE] {out_p} | passages={info['passages']:,} | bytes={info['bytes']/MB:.2f} MB | sha256={info['sha256']}")
            return 0

    t0 = time.time()
    packs: Dict[str, Dict[str, object]] = {}
    partial = args.wiki_only or args.wiktionary_only or args.cli_dev_only or args.index_only or args.shale_repo_only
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
        packs["rag_wiki_2026.txt"] = build_rag_wiki_2026_v2(
            args.wiki_mb, t2_cap=args.t2_cap, t2c_cap=args.t2c_cap, t3_cap=args.t3_cap, sec_article_cap=args.sec_cap,
        )
    if args.wiktionary_only or not partial:
        packs["rag_wiktionary_idioms.txt"] = build_rag_wiktionary_idioms(target_mb=args.wiktionary_mb)
    if args.shale_repo_only or not partial:
        d_info, c_info = build_rag_shale_repo(Path(args.repo_dir))
        packs["rag_shale_docs.txt"] = d_info
        packs["rag_shale_codebase.txt"] = c_info

    for fn in ("rag_wiki_2026.txt", "rag_wiktionary_idioms.txt", "rag_cli_dev.txt", "rag_reference_almanac.txt", "rag_everyday_extended.txt",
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
