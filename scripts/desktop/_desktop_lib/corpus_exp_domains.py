"""Stage 2/3 domain expansion builders (math, commonsense/science/howto, JS/TS, SFT v3)."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from _desktop_lib.corpus_exp_io import (
    BAD_CODE_RE,
    DOM_DIR,
    GB,
    JS_TS_SIG_RE,
    MB,
    RAW_EXP,
    REFUSAL_RE,
    SFT_DIR,
    download_file,
    hf_parquet_urls,
    hf_tree_files,
    is_leaked,
    iter_compressed_jsonl,
    log,
    norm_key,
    read_parquet_rows,
)


def build_math_high_density_domain(exact: Set[str], prefixes: Set[str], target_gb: float = 2.0) -> Dict[str, Any]:
    """Build domains/10_math_high_density.txt from FineMath-4plus + InfiWebMath-4plus + MegaMath (human web/code only)."""
    out_path = DOM_DIR / "10_math_high_density.txt"
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    target_bytes = int(target_gb * GB)
    written = 0
    docs = 0
    src_bytes: Dict[str, int] = {}

    if out_path.exists() and out_path.stat().st_size >= int(0.8 * target_bytes):
        log(f"[DOM-10] Reusing existing {out_path} ({out_path.stat().st_size/GB:.2f} GB)")
        return {"file": out_path.name, "bytes": out_path.stat().st_size, "reused": True}

    def write_doc(fh: Any, text: str, src: str) -> bool:
        nonlocal written, docs
        t = text.strip()
        if len(t) < 200 or len(t) > 25000:
            return False
        if REFUSAL_RE.search(t) or is_leaked(t[:400], exact, prefixes):
            return False
        blob = t + "\n\n"
        b = blob.encode("utf-8", errors="ignore")
        fh.write(b)
        written += len(b)
        docs += 1
        src_bytes[src] = src_bytes.get(src, 0) + len(b)
        return True

    with out_path.open("wb") as fh:
        for subset, cap_bytes in [("finemath-4plus", int(0.9 * GB)), ("infiwebmath-4plus", int(0.5 * GB))]:
            files = hf_tree_files("HuggingFaceTB/finemath", subpath=subset, exts=(".parquet",), max_files=2)
            if not files:
                urls = hf_parquet_urls("HuggingFaceTB/finemath", config=subset, split="train", max_files=2)
                files = [(f"{subset}_{i}.parquet", u) for i, u in enumerate(urls)]
            for rpath, u in files:
                if src_bytes.get(subset, 0) >= cap_bytes or written >= target_bytes:
                    break
                dst = RAW_EXP / f"{subset}_{Path(rpath).name}"
                if not download_file(u, dst):
                    continue
                for row in read_parquet_rows(dst, columns=["text"]):
                    if src_bytes.get(subset, 0) >= cap_bytes or written >= target_bytes:
                        break
                    if row.get("text"):
                        write_doc(fh, str(row["text"]), subset)

        for subset, cap_bytes in [("megamath-web-pro", int(0.45 * GB)), ("megamath-code", int(0.25 * GB))]:
            files = hf_tree_files("LLM360/MegaMath", subpath=subset, exts=(".parquet", ".jsonl.zst", ".jsonl.gz"), max_files=2)
            for rpath, u in files:
                if "synthetic" in rpath.lower() or "synthetic" in u.lower():
                    continue
                if src_bytes.get(subset, 0) >= cap_bytes or written >= target_bytes:
                    break
                dst = RAW_EXP / f"{subset}_{Path(rpath).name}"
                if not download_file(u, dst):
                    continue
                it = read_parquet_rows(dst, columns=["text"]) if dst.suffix == ".parquet" else iter_compressed_jsonl(dst)
                for row in it:
                    if src_bytes.get(subset, 0) >= cap_bytes or written >= target_bytes:
                        break
                    txt = row.get("text")
                    if txt:
                        write_doc(fh, str(txt), subset)

    log(f"[DOM-10] Wrote {out_path} ({written/GB:.2f} GB, {docs} docs) | {src_bytes}")
    return {"file": out_path.name, "bytes": written, "docs": docs, "sources": src_bytes}


def build_commonsense_science_howto(exact: Set[str], prefixes: Set[str], target_gb: float = 1.6) -> Tuple[Dict[str, Any], List[str]]:
    """Build domains/11_commonsense_science_howto.txt + science SFT pairs (OpenBookQA + ARC-Challenge train)."""
    out_path = DOM_DIR / "11_commonsense_science_howto.txt"
    target_bytes = int(target_gb * GB)
    written = 0
    docs = 0
    src_bytes: Dict[str, int] = {}
    sci_sft_blocks: List[str] = []

    def write_doc(fh: Any, text: str, src: str) -> bool:
        nonlocal written, docs
        t = text.strip()
        if len(t) < 180 or len(t) > 25000:
            return False
        if REFUSAL_RE.search(t) or is_leaked(t[:400], exact, prefixes):
            return False
        b = (t + "\n\n").encode("utf-8", errors="ignore")
        fh.write(b)
        written += len(b)
        docs += 1
        src_bytes[src] = src_bytes.get(src, 0) + len(b)
        return True

    for repo, cfg, label in [
        ("allenai/openbookqa", "additional", "openbookqa"),
        ("allenai/ai2_arc", "ARC-Challenge", "arc_challenge_train"),
    ]:
        urls = hf_parquet_urls(repo, config=cfg, split="train", max_files=1)
        for idx, u in enumerate(urls):
            dst = RAW_EXP / f"{label}_{idx}.parquet"
            if not download_file(u, dst):
                continue
            for row in read_parquet_rows(dst):
                q = str(row.get("question_stem") or row.get("question") or "").strip()
                ch = row.get("choices") or {}
                ak = str(row.get("answerKey") or "").strip()
                fact = str(row.get("fact1") or "").strip()
                if not q or not isinstance(ch, dict) or is_leaked(q, exact, prefixes):
                    continue
                labels = ch.get("label") or []
                texts = ch.get("text") or []
                ans_text = ""
                for lb, tx in zip(labels, texts):
                    if str(lb) == ak:
                        ans_text = str(tx).strip()
                        break
                if not ans_text:
                    continue
                ctx = f"Relevant science fact: {fact}\n" if fact else ""
                opts = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts))
                sci_sft_blocks.append(
                    f"User: {ctx}Answer the following science question.\n{q}\n{opts}\n"
                    f"Assistant: {ak}. {ans_text}"
                )

    if out_path.exists() and out_path.stat().st_size >= int(0.8 * target_bytes):
        log(f"[DOM-11] Reusing existing {out_path} ({out_path.stat().st_size/GB:.2f} GB)")
        return {"file": out_path.name, "bytes": out_path.stat().st_size, "reused": True}, sci_sft_blocks

    cp_subsets = [
        ("libretexts", int(0.30 * GB)),
        ("pressbooks", int(0.20 * GB)),
        ("oercommons", int(0.20 * GB)),
        ("pubmed", int(0.30 * GB)),
        ("python_enhancement_proposals", int(0.10 * GB)),
        ("ubuntu_irc", int(0.25 * GB)),
        ("wikiteam", int(0.25 * GB)),
    ]
    with out_path.open("wb") as fh:
        for sub, cap_b in cp_subsets:
            if written >= target_bytes:
                break
            files = hf_tree_files("common-pile/comma_v0.1_training_dataset", subpath=sub,
                                  exts=(".jsonl.gz", ".jsonl.zst", ".parquet"), max_files=3)
            for rpath, u in files:
                if src_bytes.get(f"cp_{sub}", 0) >= cap_b or written >= target_bytes:
                    break
                dst = RAW_EXP / f"cp_{sub}_{Path(rpath).name}"
                if not download_file(u, dst):
                    continue
                it = read_parquet_rows(dst, columns=["text"]) if dst.suffix == ".parquet" else iter_compressed_jsonl(dst)
                for row in it:
                    if src_bytes.get(f"cp_{sub}", 0) >= cap_b or written >= target_bytes:
                        break
                    if row.get("text"):
                        write_doc(fh, str(row["text"]), f"cp_{sub}")

        if written < target_bytes:
            ew_files = hf_tree_files("EssentialAI/essential-web-v1.0", subpath="data/crawl=CC-MAIN-2013-20",
                                     exts=(".parquet", ".jsonl.zst", ".jsonl.gz"), max_files=1)
            for rpath, u in ew_files:
                dst = RAW_EXP / f"ew_{Path(rpath).name}"
                if not download_file(u, dst):
                    continue
                it = read_parquet_rows(dst) if dst.suffix == ".parquet" else iter_compressed_jsonl(dst)
                for row in it:
                    if written >= target_bytes:
                        break
                    txt = row.get("text")
                    if not txt:
                        continue
                    low = str(txt)[:600].lower()
                    if any(k in low for k in ("how to ", "step 1", "tutorial", "guide", "recipe", "first, ", "instructions")):
                        write_doc(fh, str(txt), "essential_web_howto")

    log(f"[DOM-11] Wrote {out_path} ({written/GB:.2f} GB, {docs} docs) | sci_sft={len(sci_sft_blocks)} | {src_bytes}")
    return {"file": out_path.name, "bytes": written, "docs": docs, "sources": src_bytes, "sci_sft": len(sci_sft_blocks)}, sci_sft_blocks


def build_js_ts_clean(exact: Set[str], prefixes: Set[str], target_gb: float = 0.40) -> Dict[str, Any]:
    """Extract clean JS/TS supplement to lift code_js_ts (currently worst code domain at 1.474 BPB)."""
    out_path = DOM_DIR / "12_js_ts_clean.txt"
    target_bytes = int(target_gb * GB)
    if out_path.exists() and out_path.stat().st_size >= int(0.75 * target_bytes):
        log(f"[DOM-12] Reusing existing {out_path} ({out_path.stat().st_size/MB:.1f} MB)")
        return {"file": out_path.name, "bytes": out_path.stat().st_size, "reused": True}

    written = 0
    docs = 0
    seen_h: Set[int] = set()
    with out_path.open("wb") as fh:
        src_code = DOM_DIR / "02_code.txt"
        if src_code.exists():
            cur: List[str] = []
            with src_code.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line == "\n" and cur:
                        block = "".join(cur)
                        cur = []
                        if 250 <= len(block) <= 18000 and JS_TS_SIG_RE.search(block) and not BAD_CODE_RE.search(block):
                            if not is_leaked(block[:240], exact, prefixes):
                                h = hash(block[:120])
                                if h not in seen_h:
                                    seen_h.add(h)
                                    b = (block.rstrip() + "\n\n").encode("utf-8", errors="ignore")
                                    fh.write(b)
                                    written += len(b)
                                    docs += 1
                                    if written >= target_bytes:
                                        break
                    else:
                        cur.append(line)

        if written < target_bytes:
            for lang in ("data/javascript", "data/typescript"):
                files = hf_tree_files("bigcode/the-stack-smol", subpath=lang, exts=(".json", ".jsonl", ".parquet"), max_files=2)
                for rpath, u in files:
                    if written >= target_bytes:
                        break
                    dst = RAW_EXP / f"stacksmol_{Path(rpath).name}"
                    if not download_file(u, dst):
                        continue
                    it = read_parquet_rows(dst, columns=["content"]) if dst.suffix == ".parquet" else iter_compressed_jsonl(dst)
                    for row in it:
                        txt = row.get("content") or row.get("text")
                        if not txt or len(str(txt)) < 250 or len(str(txt)) > 18000:
                            continue
                        if is_leaked(str(txt)[:240], exact, prefixes):
                            continue
                        b = (str(txt).rstrip() + "\n\n").encode("utf-8", errors="ignore")
                        fh.write(b)
                        written += len(b)
                        docs += 1
                        if written >= target_bytes:
                            break

    log(f"[DOM-12] Wrote {out_path} ({written/MB:.1f} MB, {docs} docs)")
    return {"file": out_path.name, "bytes": written, "docs": docs}


def build_sft_v3(sci_sft_blocks: List[str]) -> Dict[str, Any]:
    """Combine sft_v7_balanced_v2.txt + new verified code/math/science SFT into sft_v7_balanced_v3.txt."""
    out_p = SFT_DIR / "sft_v7_balanced_v3.txt"
    blocks: List[str] = []
    sources: List[Tuple[Path, int]] = [
        (SFT_DIR / "sft_v7_balanced_v2.txt", 45000),
        (SFT_DIR / "sft_code_v7_exec_v2.txt", 25000),
        (SFT_DIR / "sft_math_v7_clean_v2.txt", 25000),
    ]
    seen: Set[str] = set()
    rng = random.Random(202613)
    for sp, cap in sources:
        if not sp.exists():
            continue
        raw = sp.read_text(encoding="utf-8", errors="ignore").replace("\r", "")
        cur_blks = [b.strip() for b in raw.split("\n\n") if "Assistant:" in b]
        rng.shuffle(cur_blks)
        added = 0
        for b in cur_blks:
            k = norm_key(b)[:120]
            if k in seen:
                continue
            seen.add(k)
            blocks.append(b)
            added += 1
            if added >= cap:
                break
    for b in sci_sft_blocks:
        k = norm_key(b)[:120]
        if k not in seen:
            seen.add(k)
            blocks.append(b)
    rng.shuffle(blocks)
    out_p.write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")
    log(f"[SFT-V3] Wrote {out_p} ({len(blocks)} pairs, {out_p.stat().st_size/MB:.1f} MB)")
    return {"path": str(out_p), "pairs": len(blocks), "bytes": out_p.stat().st_size}
