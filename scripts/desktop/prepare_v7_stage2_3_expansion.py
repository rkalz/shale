#!/usr/bin/env python3
"""Phase 3G: Human-only data expansion + BPB-rebalanced Stage 2 & Stage 3 shards for Shale v7.

Strict standing rules:
  - Anti-collapse: human-authored, permissive data ONLY. Explicitly skips
    mega-math-synthetic, Nemotron-CC-Math, and Dolmino synthetic subsets.
  - Zero test leakage: exact normalized + 80-char prefix dedup against
    arc_easy_test, gsm8k_test, mbpp_test, piqa_valid, hellaswag_valid,
    and val_v7_balanced.txt. Keep PIQA & HellaSwag pure OOD (no train pulls).
  - Resumable & fast: uses aria2c multi-connection downloads + zstd/gzip +
    pyarrow parquet via PYTHONPATH=/mnt/f/shale-data/.pydeps.

Outputs:
  - /mnt/f/shale-data/rlvr/python_rlvr_expanded.jsonl
  - /mnt/f/shale-data/rlvr/math_rlvr_expanded.jsonl
  - /mnt/f/shale-data/v7/sft/sft_code_v7_exec_v2.txt
  - /mnt/f/shale-data/v7/sft/sft_math_v7_clean_v2.txt
  - /mnt/f/shale-data/v7/sft/sft_v7_balanced_v3.txt
  - /mnt/f/shale-data/v7/domains/10_math_high_density.txt
  - /mnt/f/shale-data/v7/domains/11_commonsense_science_howto.txt
  - /mnt/f/shale-data/v7/domains/12_js_ts_clean.txt
  - /mnt/f/shale-data/v7/pretrain_v7_stage2_rebal_32k.siltok  (~1.5B-2.0B fresh tokens)
  - /mnt/f/shale-data/v7/pretrain_v7_stage3_anneal_32k.siltok (~0.8B-1.2B high-density + ~7% SFT v3)
  - /mnt/f/shale-data/v7/stage2_3_manifest.json
"""

from __future__ import annotations

import argparse
import array
import ast
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_EXP = V7_DIR / "raw_stage2_3"
SFT_DIR = V7_DIR / "sft"
EVALS_DIR = DATA_DIR / "evals"
RLVR_DIR = DATA_DIR / "rlvr"
TOKENIZER_JSON = V7_DIR / "shale_32k_v7.tokenizer.json"
SILBPE_PATH = V7_DIR / "shale_32k_v7.silbpe"
MANIFEST_PATH = V7_DIR / "stage2_3_manifest.json"

PYDEPS = DATA_DIR / ".pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "rlvr"))
import verifiers as V  # noqa: E402

SIL_TOK_MAGIC = 0x4B544C53  # "SLTK"
SIL_TOK_VERSION = 1
MB = 1024 * 1024
GB = 1024 * 1024 * 1024

REFUSAL_RE = re.compile(
    r"\b(As an AI|As a language model|I'm sorry, I cannot|I cannot assist|I can't fulfill)\b",
    re.IGNORECASE,
)
CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")

# Strictly forbidden synthetic substrings (anti-collapse safeguard)
SYNTH_FORBIDDEN = ("mega-math-synthetic", "nemotron-cc-math", "dolmino", "synthetic")

# BPB-informed Stage 2 weights (21-category MoE inspection dial):
# Upweight starved domains (everyday/DIY ppl=56.2, wiki2026 ppl=33.0, web_edu ppl=25.7,
# math, JS/TS ppl=12.6); trim already-strong C/C++/SQL/Rust/Zig share.
STAGE2_MIX_GB = {
    "09_everyday_howto.txt": 1.35,
    "11_commonsense_science_howto.txt": 1.05,
    "01_web_edu.txt": 1.45,
    "06_wikipedia_2026.txt": 0.70,
    "04_math_stem.txt": 0.65,
    "10_math_high_density.txt": 0.90,
    "05_textbooks_oer.txt": 0.45,
    "07_papers.txt": 0.40,
    "03_stackexchange.txt": 0.45,
    "02_code.txt": 0.40,
    "12_js_ts_clean.txt": 0.35,
    "08_books.txt": 0.12,
}

# Stage 3 high-density annealing mix (~0.8B-1.2B tokens total including ~7% SFT v3)
# Restores 02_code & 03_stackexchange against Stage 2 trim drift + mixes fresh MIT-clean domains 13-21
# (~0.324 GB / ~6% combined; 21_literature_poetry ~0.2%, well below 3-5% archaic cap).
STAGE3_MIX_GB = {
    "05_textbooks_oer.txt": 0.70,
    "06_wikipedia_2026.txt": 0.55,
    "10_math_high_density.txt": 0.80,
    "04_math_stem.txt": 0.40,
    "01_web_edu.txt": 0.65,
    "11_commonsense_science_howto.txt": 0.45,
    "02_code.txt": 0.55,
    "12_js_ts_clean.txt": 0.18,
    "07_papers.txt": 0.22,
    "03_stackexchange.txt": 0.40,
    "13_llm_research.txt": 0.06,
    "14_astronomy_astro.txt": 0.16,
    "15_ancient_linguistics.txt": 0.008,
    "16_systems_os_hw_fpga.txt": 0.010,
    "17_oss_core_multi_isa.txt": 0.033,
    "18_crypto_math.txt": 0.016,
    "19_networking_protocols.txt": 0.013,
    "20_ethics_philosophy.txt": 0.012,
    "21_literature_poetry.txt": 0.012,
}

NEW_DOMAINS_13_21 = (
    "13_llm_research.txt",
    "14_astronomy_astro.txt",
    "15_ancient_linguistics.txt",
    "16_systems_os_hw_fpga.txt",
    "17_oss_core_multi_isa.txt",
    "18_crypto_math.txt",
    "19_networking_protocols.txt",
    "20_ethics_philosophy.txt",
    "21_literature_poetry.txt",
)

JS_TS_SIG_RE = re.compile(
    r"(?:\b(?:const|let|export\s+(?:default|function|class|const|interface|type)|"
    r"interface\s+\w+|async\s+function|module\.exports|import\s+\{[^}]+\}\s+from)\b|=>)"
)
BAD_CODE_RE = re.compile(r"\b(?:fn\s+main\s*\(|#include\s*<|SELECT\s+.+\s+FROM\s+|CREATE\s+TABLE)\b")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def norm_key(text: str) -> str:
    return WS_RE.sub(" ", text.strip().lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(4 * MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def check_human_safe_url(url: str) -> None:
    low = url.lower()
    for bad in SYNTH_FORBIDDEN:
        if bad in low:
            raise ValueError(f"Anti-collapse violation: refused synthetic URL {url}")


def fetch_json(url: str, timeout: int = 45) -> Optional[Any]:
    check_human_safe_url(url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "shale-v7-exp/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        log(f"  [WARN] fetch_json failed ({url[:90]}...): {e}")
        return None


def download_file(url: str, dst: Path, timeout: int = 180) -> bool:
    check_human_safe_url(url)
    if dst.exists() and dst.stat().st_size > 0:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    if shutil.which("aria2c"):
        cmd = [
            "aria2c", "-x", "8", "-s", "8", "-k", "1M",
            "--continue=true", "--max-tries=3", "--retry-wait=2",
            "--timeout=60", "--connect-timeout=20",
            "--summary-interval=0", "--console-log-level=warn",
            "-d", str(dst.parent), "-o", tmp.name, url,
        ]
        try:
            rc = subprocess.run(cmd, timeout=timeout, check=False).returncode
            if rc == 0 and tmp.exists() and tmp.stat().st_size > 0:
                tmp.replace(dst)
                return True
        except Exception as e:
            log(f"  [WARN] aria2c failed for {dst.name}: {e}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "shale-v7-exp/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            while True:
                buf = resp.read(1 * MB)
                if not buf:
                    break
                out.write(buf)
        if tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(dst)
            return True
    except Exception as e:
        log(f"  [WARN] urllib download failed for {dst.name}: {e}")
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass
    return False


def hf_parquet_urls(repo: str, config: str = "", split: str = "train", max_files: int = 2) -> List[str]:
    check_human_safe_url(f"{repo}/{config}")
    url = f"https://datasets-server.huggingface.co/parquet?dataset={repo}"
    if config:
        url += f"&config={config}"
    meta = fetch_json(url)
    if not meta or "parquet_files" not in meta:
        return []
    files = []
    for pf in meta["parquet_files"]:
        if split and pf.get("split") != split:
            continue
        if config and pf.get("config") != config:
            continue
        u = pf.get("url", "")
        if u and not any(bad in u.lower() for bad in SYNTH_FORBIDDEN):
            files.append(u)
    return files[:max_files]


def hf_tree_files(repo: str, subpath: str = "", exts: Tuple[str, ...] = (".parquet", ".jsonl.gz", ".jsonl.zst", ".json.gz"),
                  max_files: int = 4) -> List[Tuple[str, str]]:
    """Query HF repo tree API for direct resolve URLs (handles large/gated checks cleanly)."""
    check_human_safe_url(f"{repo}/{subpath}")
    api = f"https://huggingface.co/api/datasets/{repo}/tree/main"
    if subpath:
        api += f"/{subpath.strip('/')}"
    data = fetch_json(api)
    if not isinstance(data, list):
        return []
    out: List[Tuple[str, str]] = []
    for entry in data:
        if entry.get("type") != "file":
            continue
        p = entry.get("path", "")
        if any(bad in p.lower() for bad in SYNTH_FORBIDDEN):
            continue
        if p.endswith(exts):
            u = f"https://huggingface.co/datasets/{repo}/resolve/main/{p}"
            out.append((p, u))
            if len(out) >= max_files:
                break
    return out


def read_parquet_rows(path: Path, columns: Optional[List[str]] = None) -> Iterable[Dict[str, Any]]:
    import pyarrow.parquet as pq  # type: ignore

    pf = pq.ParquetFile(str(path))
    avail = set(pf.schema_arrow.names)
    cols = [c for c in columns if c in avail] if columns else None
    for batch in pf.iter_batches(batch_size=2048, columns=cols):
        for row in batch.to_pylist():
            yield row


def iter_compressed_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if path.name.endswith(".zst"):
        proc = subprocess.Popen(
            ["zstd", "-dc", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="ignore",
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except Exception:
                        pass
        finally:
            proc.stdout.close()
            proc.wait()
    elif path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except Exception:
                        pass
    else:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except Exception:
                        pass


def build_leakage_sets() -> Tuple[Set[str], Set[str]]:
    """Build exact normalized + 80-char prefix leakage exclusion sets."""
    exact: Set[str] = set()
    prefixes: Set[str] = set()

    def add_text(t: str) -> None:
        k = norm_key(t)
        if len(k) >= 16:
            exact.add(k)
            if len(k) >= 80:
                prefixes.add(k[:80])

    for fn in ("arc_easy_test.jsonl", "gsm8k_test.jsonl", "mbpp_test.jsonl",
               "piqa_valid.jsonl", "hellaswag_valid.jsonl"):
        p = EVALS_DIR / fn
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                for key in ("question", "prompt", "ctx", "goal"):
                    if isinstance(row.get(key), str):
                        add_text(row[key])

    val_p = V7_DIR / "val_v7_balanced.txt"
    if val_p.exists():
        for doc in val_p.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            if len(doc.strip()) >= 80:
                prefixes.add(norm_key(doc)[:80])
    log(f"Loaded leakage sets: exact={len(exact)} prefixes={len(prefixes)}")
    return exact, prefixes


def is_leaked(text: str, exact: Set[str], prefixes: Set[str]) -> bool:
    k = norm_key(text)
    if not k:
        return True
    if k in exact:
        return True
    if len(k) >= 80 and k[:80] in prefixes:
        return True
    return False


def extract_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
        i += 1
    ans = "".join(out).strip()
    return ans if ans else None


def clean_math_solution(sol: str) -> str:
    return CALC_TAG_RE.sub("", sol).strip()


def make_stdio_assert_tests(inputs: List[str], outputs: List[str], max_tests: int = 3) -> List[str]:
    """Turn stdio input/output pairs into deterministic inline Python harness asserts."""
    tests: List[str] = []
    for inp, out in list(zip(inputs, outputs))[:max_tests]:
        if inp is None or out is None:
            continue
        s_in = str(inp)
        s_out = str(out).strip()
        if len(s_in) > 2000 or len(s_out) > 1000 or not s_out:
            continue
        # Wrap code as a pure function test when verifying via verifiers.py
        # (no forbidden imports; uses StringIO or explicit function call in RLVR records)
        tests.append(f"__IO__::{json.dumps({'input': s_in, 'output': s_out})}")
    return tests


def build_python_rlvr_and_sft(exact: Set[str], prefixes: Set[str], target_rlvr: int = 5500) -> Dict[str, Any]:
    """Expand verifiable Python RLVR (169 -> 5,000+) & sft_code_v7_exec_v2.txt."""
    out_rlvr = RLVR_DIR / "python_rlvr_expanded.jsonl"
    out_sft = SFT_DIR / "sft_code_v7_exec_v2.txt"
    existing_sft = SFT_DIR / "sft_code_v7_exec.txt"
    stats: Dict[str, Any] = {"sources": {}, "rlvr_count": 0, "sft_new_pairs": 0}

    records: List[Dict[str, Any]] = []
    sft_blocks: List[str] = []
    seen_q: Set[str] = set()

    def try_add_problem(src: str, pid: str, prompt: str, code: str, test_list: List[str],
                        test_imports: Optional[List[str]] = None) -> bool:
        if not prompt or not code or not test_list:
            return False
        if len(prompt) < 30 or len(prompt) > 3500 or len(code) > 4000:
            return False
        if is_leaked(prompt, exact, prefixes):
            return False
        qk = norm_key(prompt)[:120]
        if qk in seen_q:
            return False
        safe, _rsn = V.check_safe_ast(code)
        if not safe:
            return False
        seen_q.add(qk)
        records.append({
            "id": pid,
            "source": src,
            "prompt": prompt.strip(),
            "test_imports": test_imports or [],
            "test_list": test_list[:5],
            "reference_code": code.strip(),
        })
        sft_blocks.append(
            "User: Write a Python function to solve the following task. Return only valid Python code.\n\n"
            f"{prompt.strip()}\nAssistant: ```python\n{code.strip()}\n```"
        )
        return True

    # 1. codeparrot/apps (direct train.jsonl, filter introductory + interview)
    apps_added = 0
    apps_dst = RAW_EXP / "apps_train.jsonl"
    if download_file("https://huggingface.co/datasets/codeparrot/apps/resolve/main/train.jsonl", apps_dst, timeout=300):
        for r_i, row in enumerate(iter_compressed_jsonl(apps_dst)):
            if len(records) >= target_rlvr:
                break
            diff = str(row.get("difficulty") or "").strip().lower()
            if diff not in ("introductory", "interview"):
                continue
            q = str(row.get("question") or "").strip()
            sols_raw = row.get("solutions")
            io_raw = row.get("input_output")
            if not q or not sols_raw or not io_raw:
                continue
            try:
                sols = json.loads(sols_raw) if isinstance(sols_raw, str) else list(sols_raw)
                io = json.loads(io_raw) if isinstance(io_raw, str) else dict(io_raw)
            except Exception:
                continue
            if not sols or not isinstance(io, dict):
                continue
            code = str(sols[0]).strip()
            ins = io.get("inputs") or []
            outs = io.get("outputs") or []
            fn_name = io.get("fn_name")
            tests: List[str] = []
            if fn_name and ins and outs:
                for inp_args, exp_out in list(zip(ins, outs))[:4]:
                    try:
                        args_src = ", ".join(repr(a) for a in (inp_args if isinstance(inp_args, list) else [inp_args]))
                        tests.append(f"assert {fn_name}({args_src}) == {repr(exp_out)}")
                    except Exception:
                        pass
            elif ins and outs:
                tests = make_stdio_assert_tests(ins, outs, max_tests=3)
            pid = f"apps_{diff}_{row.get('problem_id', r_i)}"
            if try_add_problem(f"apps_{diff}", pid, q, code, tests):
                apps_added += 1
    stats["sources"]["apps"] = apps_added
    log(f"[PY-RLVR] APPS added={apps_added} (total={len(records)})")

    # 2. likaixin/TACO-verified (train) if still below target
    taco_added = 0
    if len(records) < target_rlvr:
        urls = hf_parquet_urls("likaixin/TACO-verified", config="default", split="train", max_files=2)
        for idx, u in enumerate(urls):
            dst = RAW_EXP / f"taco_verified_train_{idx}.parquet"
            if not download_file(u, dst):
                continue
            for r_i, row in enumerate(read_parquet_rows(dst)):
                if len(records) >= target_rlvr:
                    break
                q = str(row.get("question") or "").strip()
                sols_raw = row.get("solutions")
                io_raw = row.get("input_output")
                if not q or not sols_raw or not io_raw:
                    continue
                try:
                    sols = json.loads(sols_raw) if isinstance(sols_raw, str) else list(sols_raw)
                    io = json.loads(io_raw) if isinstance(io_raw, str) else dict(io_raw)
                except Exception:
                    continue
                if not sols or not isinstance(io, dict):
                    continue
                code = str(sols[0]).strip()
                ins = io.get("inputs") or []
                outs = io.get("outputs") or []
                fn_name = io.get("fn_name")
                tests = []
                if fn_name and ins and outs:
                    for inp_args, exp_out in list(zip(ins, outs))[:4]:
                        try:
                            args_src = ", ".join(repr(a) for a in (inp_args if isinstance(inp_args, list) else [inp_args]))
                            tests.append(f"assert {fn_name}({args_src}) == {repr(exp_out)}")
                        except Exception:
                            pass
                elif ins and outs:
                    tests = make_stdio_assert_tests(ins, outs, max_tests=3)
                if try_add_problem("taco_verified", f"tacov_{idx}_{r_i}", q, code, tests):
                    taco_added += 1
    stats["sources"]["taco_verified"] = taco_added
    log(f"[PY-RLVR] TACO-verified added={taco_added} (total={len(records)})")

    # 3. Supplement: open-thoughts/CodeContests only (avoid slow deepmind/code_contests)
    cc_added = 0
    if len(records) < target_rlvr:
        urls = hf_parquet_urls("open-thoughts/CodeContests", config="", split="train", max_files=2)
        for idx, u in enumerate(urls):
            dst = RAW_EXP / f"cc_open-thoughts_CodeContests_{idx}.parquet"
            if not download_file(u, dst):
                continue
            for r_i, row in enumerate(read_parquet_rows(dst)):
                if len(records) >= target_rlvr:
                    break
                q = str(row.get("description") or "").strip()
                sols = row.get("solutions") or {}
                pub = row.get("public_tests") or {}
                if not isinstance(sols, dict) or not isinstance(pub, dict):
                    continue
                langs = sols.get("language") or []
                codes = sols.get("solution") or []
                py_code = ""
                for lg, cd in zip(langs, codes):
                    if str(lg) in ("3", "PYTHON3", "python3", "python"):
                        py_code = str(cd).strip()
                        break
                ins = pub.get("input") or []
                outs = pub.get("output") or []
                tests = make_stdio_assert_tests(ins, outs, max_tests=3)
                if py_code and try_add_problem("code_contests", f"cc_{idx}_{r_i}", q, py_code, tests):
                    cc_added += 1
    stats["sources"]["code_contests"] = cc_added
    log(f"[PY-RLVR] CodeContests added={cc_added} (total={len(records)})")

    # Write expanded RLVR jsonl (keep MBPP train rows included as well)
    RLVR_DIR.mkdir(parents=True, exist_ok=True)
    with out_rlvr.open("w", encoding="utf-8", newline="\n") as f:
        mbpp_p = RLVR_DIR / "mbpp_train.jsonl"
        if mbpp_p.exists():
            for line in mbpp_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    f.write(line + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats["rlvr_count"] = len(records) + (170 if (RLVR_DIR / "mbpp_train.jsonl").exists() else 0)
    stats["sft_new_pairs"] = len(sft_blocks)

    # Build sft_code_v7_exec_v2.txt = existing sft_code_v7_exec.txt + new verified solutions
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    with out_sft.open("w", encoding="utf-8", newline="\n") as f:
        if existing_sft.exists():
            f.write(existing_sft.read_text(encoding="utf-8", errors="ignore").rstrip() + "\n\n")
        if sft_blocks:
            f.write("\n\n".join(sft_blocks) + "\n\n")
    stats["sft_bytes"] = out_sft.stat().st_size
    log(f"[PY-RLVR] Wrote {out_rlvr} ({stats['rlvr_count']} items) & {out_sft} ({stats['sft_bytes']/MB:.1f} MB)")
    return stats


def build_math_rlvr_and_sft(exact: Set[str], prefixes: Set[str]) -> Dict[str, Any]:
    """Pull EleutherAI/hendrycks_math train (7,500 human competition math problems)."""
    out_rlvr = RLVR_DIR / "math_rlvr_expanded.jsonl"
    out_sft = SFT_DIR / "sft_math_v7_clean_v2.txt"
    existing_sft = SFT_DIR / "sft_math_v7_clean.txt"
    subjects = [
        "algebra", "counting_and_probability", "geometry",
        "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
    ]
    records: List[Dict[str, Any]] = []
    sft_blocks: List[str] = []
    for subj in subjects:
        urls = hf_parquet_urls("EleutherAI/hendrycks_math", config=subj, split="train", max_files=2)
        if not urls:
            # Try mirror without config splitting
            continue
        for idx, u in enumerate(urls):
            dst = RAW_EXP / f"hendrycks_{subj}_{idx}.parquet"
            if not download_file(u, dst):
                continue
            for r_i, row in enumerate(read_parquet_rows(dst)):
                prob = str(row.get("problem") or "").strip()
                sol = clean_math_solution(str(row.get("solution") or ""))
                if not prob or not sol or is_leaked(prob, exact, prefixes):
                    continue
                boxed = extract_boxed(sol)
                if not boxed:
                    continue
                records.append({
                    "id": f"math_{subj}_{idx}_{r_i}",
                    "subject": subj,
                    "level": str(row.get("level") or ""),
                    "question": prob,
                    "answer_text": sol,
                    "gold_number": boxed,
                })
                sft_blocks.append(
                    "User: Solve this math problem step by step and put your final answer in \\boxed{}.\n\n"
                    f"{prob}\nAssistant: {sol}"
                )

    with out_rlvr.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_sft.open("w", encoding="utf-8", newline="\n") as f:
        if existing_sft.exists():
            f.write(existing_sft.read_text(encoding="utf-8", errors="ignore").rstrip() + "\n\n")
        if sft_blocks:
            f.write("\n\n".join(sft_blocks) + "\n\n")

    stats = {
        "hendrycks_math_train": len(records),
        "sft_bytes": out_sft.stat().st_size,
        "rlvr_bytes": out_rlvr.stat().st_size,
    }
    log(f"[MATH-RLVR] Wrote {out_rlvr} ({len(records)} problems) & {out_sft} ({stats['sft_bytes']/MB:.1f} MB)")
    return stats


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
        # 1. HuggingFaceTB/finemath (finemath-4plus & infiwebmath-4plus)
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

        # 2. LLM360/MegaMath — ONLY human megamath-web-pro & megamath-code (skip qa/translated/synthetic!)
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

    # Pull OpenBookQA train + ARC-Challenge train (strictly disjoint from ARC-Easy test; PIQA/HellaSwag stay OOD)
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

    # Untapped Common Pile Comma v0.1 subsets (arXiv:2506.05209)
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

        # Optional Essential-Web v1.0 pre-LLM human web (CC-MAIN-2013-20) procedural/tutorial/narrative sample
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
                    # Keep procedural/how-to/tutorial-leaning human docs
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
        # 1. Clean JS/TS files filtered from our existing permissive 02_code.txt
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

        # 2. Supplement from bigcode/the-stack-smol (if accessible & ungated)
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


def read_silbpe_vocab_size(path: Path) -> int:
    with path.open("rb") as f:
        hdr = f.read(16)
    _magic, _ver, vocab_size, _flags = struct.unpack("<4I", hdr)
    return int(vocab_size)


def sample_domain_chunks(path: Path, start_frac: float, want_bytes: int, chunk_bytes: int = 256 * 1024) -> List[bytes]:
    if not path.exists() or want_bytes <= 0:
        return []
    sz = path.stat().st_size
    if sz <= 0:
        return []
    start = int(sz * start_frac)
    if start >= sz:
        start = 0
    chunks: List[bytes] = []
    got = 0
    with path.open("rb") as f:
        f.seek(start)
        while got < want_bytes:
            take = min(chunk_bytes, want_bytes - got)
            data = f.read(take)
            if not data:
                # Wrap only if explicitly needed for small high-value files
                if got == 0:
                    f.seek(0)
                    continue
                break
            chunks.append(data)
            got += len(data)
    return chunks


def build_hf_to_silbpe_lut(tokenizer_json_path: Path, silbpe_path: Path) -> List[int]:
    """Build exact bijection LUT mapping raw HF tokenizer.json IDs -> shale_32k_v7.silbpe IDs.

    HF ByteLevel BPE assigns single-byte tokens (1..256) in alphabet order whereas
    export_silbpe_v2() orders them strictly as 1..256 by raw byte value 0..255.
    """
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(str(tokenizer_json_path))
    hf_vocab = tok.get_vocab()
    with silbpe_path.open("rb") as f:
        hdr = struct.unpack("<Iiiiiiiii", f.read(36))
        vocab_size = int(hdr[2])
        f.read(vocab_size + 4 * vocab_size)
        lens = struct.unpack(f"<{vocab_size}i", f.read(4 * vocab_size))
        sil_toks = [f.read(l).decode("utf-8") for l in lens]
    lut = [0] * vocab_size
    for sil_id, s in enumerate(sil_toks):
        lut[int(hf_vocab[s])] = sil_id
    assert len(set(lut)) == vocab_size, "HF->silbpe LUT is not a bijection!"
    assert lut[0] == 0, f"Expected lut[0]==0, got {lut[0]}"
    return lut


def build_val_16grams(step: int = 4) -> Set[Tuple[str, ...]]:
    """Build 16-word shingle set from val_v7_balanced.txt for pre-encode overlap scrubbing."""
    val_p = V7_DIR / "val_v7_balanced.txt"
    if not val_p.exists():
        return set()
    words = WORD_RE.findall(val_p.read_text(encoding="utf-8", errors="ignore").lower())
    if len(words) < 16:
        return set()
    grams = {tuple(words[i : i + 16]) for i in range(0, len(words) - 15, step)}
    log(f"[VAL-SCRUB] Loaded {len(grams):,} 16-word val shingles (step={step})")
    return grams


def scrub_val_overlaps(text: str, val_grams: Set[Tuple[str, ...]]) -> Tuple[str, int]:
    """Drop any \\n\\n-delimited block containing a 16-word shingle matching val_v7_balanced.txt."""
    if not val_grams:
        return text, 0
    blocks = text.split("\n\n")
    kept: List[str] = []
    dropped = 0
    for blk in blocks:
        if not blk.strip():
            continue
        words = WORD_RE.findall(blk.lower())
        hit = False
        if len(words) >= 16:
            for i in range(0, len(words) - 15, 4):
                if tuple(words[i : i + 16]) in val_grams:
                    hit = True
                    break
        if hit:
            dropped += 1
        else:
            kept.append(blk)
    return "\n\n".join(kept), dropped


_SCRUB_VAL_GRAMS: Set[Tuple[str, ...]] = set()


def _scrub_chunk_bytes(blob: bytes) -> Tuple[str, int]:
    """Worker helper for copy-on-write forked val-overlap scrubbing."""
    txt = blob.decode("utf-8", errors="ignore")
    if not _SCRUB_VAL_GRAMS:
        return txt, 0
    return scrub_val_overlaps(txt, _SCRUB_VAL_GRAMS)


def encode_siltok_interleaved(
    out_path: Path,
    mix_gb: Dict[str, float],
    start_frac_map: Dict[str, float],
    sft_path: Optional[Path] = None,
    sft_target_frac: float = 0.0,
    seed: int = 202613,
    val_grams: Optional[Set[Tuple[str, ...]]] = None,
) -> Dict[str, Any]:
    """Encode interleaved chunks into a u16 .siltok binary matching load_tok_cache_mmap()."""
    from tokenizers import Tokenizer  # type: ignore

    try:
        import numpy as np  # type: ignore
        lut_np = None
    except ImportError:
        np = None  # type: ignore
        lut_np = None

    tok = Tokenizer.from_file(str(TOKENIZER_JSON))
    vocab_size = read_silbpe_vocab_size(SILBPE_PATH)
    assert vocab_size <= 65535, f"u16 .siltok requires vocab <= 65535, got {vocab_size}"
    hf_to_sil = build_hf_to_silbpe_lut(TOKENIZER_JSON, SILBPE_PATH)
    if np is not None:
        lut_np = np.asarray(hf_to_sil, dtype=np.uint16)
    eos_id = 0

    rng = random.Random(seed)
    pool: List[Tuple[str, bytes]] = []
    per_dom_bytes: Dict[str, int] = {}
    for fname, gb in mix_gb.items():
        p = DOM_DIR / fname
        want = int(gb * GB)
        sf = start_frac_map.get(fname, 0.0)
        chs = sample_domain_chunks(p, sf, want)
        per_dom_bytes[fname] = sum(len(c) for c in chs)
        for c in chs:
            pool.append((fname, c))

    if sft_path and sft_path.exists() and sft_target_frac > 0.0:
        base_b = sum(per_dom_bytes.values())
        want_sft = int(base_b * sft_target_frac / max(0.05, 1.0 - sft_target_frac))
        raw_sft = sft_path.read_bytes()
        sft_got = 0
        while sft_got < want_sft and raw_sft:
            take = min(256 * 1024, want_sft - sft_got)
            off = sft_got % max(1, len(raw_sft))
            sl = raw_sft[off : off + take]
            if not sl:
                break
            pool.append(("sft_v3", sl))
            sft_got += len(sl)
        per_dom_bytes["sft_v3"] = sft_got

    rng.shuffle(pool)
    tmp = out_path.with_suffix(".siltok.part")
    n_tok = 0
    val_docs_dropped = 0
    t0 = time.time()

    use_fork = bool(val_grams) and len(pool) >= 64 and ("fork" in multiprocessing.get_all_start_methods())
    global _SCRUB_VAL_GRAMS
    _SCRUB_VAL_GRAMS = val_grams if val_grams else set()
    n_workers = min(8, os.cpu_count() or 4)
    macro_batch = 64
    next_log = 2000

    def _encode_and_write(out_fh: Any, batch_texts: List[str]) -> int:
        if not batch_texts:
            return 0
        encs = tok.encode_batch(batch_texts)
        if np is not None and lut_np is not None:
            parts = []
            eos_arr = np.array([eos_id], dtype=np.int64)
            for e in encs:
                if e.ids:
                    parts.append(np.asarray(e.ids, dtype=np.int64))
                parts.append(eos_arr)
            if not parts:
                return 0
            all_ids = np.concatenate(parts)
            mapped = lut_np[all_ids]
            out_fh.write(mapped.tobytes())
            return int(mapped.size)
        arr = array.array("H")
        for e in encs:
            arr.extend(hf_to_sil[tid] for tid in e.ids)
            arr.append(eos_id)
        out_fh.write(arr.tobytes())
        return len(arr)

    executor = (
        concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("fork"),
        )
        if use_fork
        else None
    )
    try:
        with tmp.open("wb") as out:
            # Placeholder 24-byte header
            out.write(struct.pack("<4IQ", SIL_TOK_MAGIC, SIL_TOK_VERSION, vocab_size, 2, 0))
            for start in range(0, len(pool), macro_batch):
                blobs = [blob for _dom, blob in pool[start : start + macro_batch]]
                if executor is not None:
                    scrubbed = list(executor.map(_scrub_chunk_bytes, blobs))
                elif val_grams:
                    scrubbed = [scrub_val_overlaps(b.decode("utf-8", errors="ignore"), val_grams) for b in blobs]
                else:
                    scrubbed = [(b.decode("utf-8", errors="ignore"), 0) for b in blobs]

                batch_texts: List[str] = []
                for txt, d in scrubbed:
                    val_docs_dropped += d
                    if txt.strip():
                        batch_texts.append(txt)
                n_tok += _encode_and_write(out, batch_texts)

                done = min(len(pool), start + macro_batch)
                if done >= next_log:
                    log(f"  [ENC {out_path.name}] {done}/{len(pool)} chunks -> {n_tok/1e6:.1f}M tok | val_drop={val_docs_dropped} ({time.time()-t0:.1f}s)")
                    next_log += 2000
            out.seek(0)
            out.write(struct.pack("<4IQ", SIL_TOK_MAGIC, SIL_TOK_VERSION, vocab_size, 2, n_tok))
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
        _SCRUB_VAL_GRAMS = set()

    tmp.replace(out_path)
    dt = time.time() - t0
    log(f"[SILTOK] Wrote {out_path}: {n_tok:,} tokens ({out_path.stat().st_size/GB:.2f} GB) | val_docs_dropped={val_docs_dropped} in {dt:.1f}s")
    return {
        "path": str(out_path),
        "tokens": n_tok,
        "bytes": out_path.stat().st_size,
        "vocab_size": vocab_size,
        "elapsed_sec": round(dt, 1),
        "val_docs_dropped": val_docs_dropped,
        "per_domain_bytes": per_dom_bytes,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-encode", action="store_true")
    ap.add_argument("--stage3-only", action="store_true", help="Only rebuild pretrain_v7_stage3_anneal_32k.siltok with domains 13-21 & val scrubbing")
    ap.add_argument("--target-rlvr", type=int, default=5500)
    ap.add_argument("--math-gb", type=float, default=2.0)
    ap.add_argument("--howto-gb", type=float, default=1.6)
    ap.add_argument("--jsts-gb", type=float, default=0.40)
    args = ap.parse_args()

    if args.stage3_only:
        manifest: Dict[str, Any] = {}
        if MANIFEST_PATH.exists():
            try:
                manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            except Exception:
                manifest = {}
        val_grams = build_val_16grams(step=4)
        s3_start = {fname: 0.58 for fname in STAGE3_MIX_GB}
        for new_f in ("10_math_high_density.txt", "11_commonsense_science_howto.txt", "12_js_ts_clean.txt"):
            s3_start[new_f] = 0.55
        for new_f in NEW_DOMAINS_13_21:
            s3_start[new_f] = 0.0
        manifest["stage3_siltok"] = encode_siltok_interleaved(
            V7_DIR / "pretrain_v7_stage3_anneal_32k.siltok",
            STAGE3_MIX_GB, s3_start,
            sft_path=SFT_DIR / "sft_v7_balanced_v3.txt",
            sft_target_frac=0.07,
            seed=20261303,
            val_grams=val_grams,
        )
        manifest["stage3_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log(f"[DONE] Updated stage3_siltok in {MANIFEST_PATH}")
        return 0

    RAW_EXP.mkdir(parents=True, exist_ok=True)
    exact, prefixes = build_leakage_sets()

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "strict human-only anti-collapse (zero synthetic math/text); zero test leakage",
    }

    manifest["python_rlvr"] = build_python_rlvr_and_sft(exact, prefixes, target_rlvr=args.target_rlvr)
    manifest["math_rlvr"] = build_math_rlvr_and_sft(exact, prefixes)
    manifest["dom_10_math_high_density"] = build_math_high_density_domain(exact, prefixes, target_gb=args.math_gb)
    dom11, sci_sft = build_commonsense_science_howto(exact, prefixes, target_gb=args.howto_gb)
    manifest["dom_11_commonsense_science_howto"] = dom11
    manifest["dom_12_js_ts_clean"] = build_js_ts_clean(exact, prefixes, target_gb=args.jsts_gb)
    manifest["sft_v3"] = build_sft_v3(sci_sft)

    if not args.skip_encode:
        val_grams = build_val_16grams(step=4)
        # Start Stage 2 past Stage 1's ~10.3% byte slice (720.9M / 6.999B tok) so shards are fresh & disjoint
        s2_start = {fname: 0.15 for fname in STAGE2_MIX_GB}
        for new_f in ("10_math_high_density.txt", "11_commonsense_science_howto.txt", "12_js_ts_clean.txt"):
            s2_start[new_f] = 0.0
        # Stage 3 draws from the tail slice disjoint from Stage 2 (+ fresh domains 13-21 at 0.0)
        s3_start = {fname: 0.58 for fname in STAGE3_MIX_GB}
        for new_f in ("10_math_high_density.txt", "11_commonsense_science_howto.txt", "12_js_ts_clean.txt"):
            s3_start[new_f] = 0.55
        for new_f in NEW_DOMAINS_13_21:
            s3_start[new_f] = 0.0

        manifest["stage2_siltok"] = encode_siltok_interleaved(
            V7_DIR / "pretrain_v7_stage2_rebal_32k.siltok",
            STAGE2_MIX_GB, s2_start, seed=20261302,
            val_grams=val_grams,
        )
        manifest["stage3_siltok"] = encode_siltok_interleaved(
            V7_DIR / "pretrain_v7_stage3_anneal_32k.siltok",
            STAGE3_MIX_GB, s3_start,
            sft_path=SFT_DIR / "sft_v7_balanced_v3.txt",
            sft_target_frac=0.07,
            seed=20261303,
            val_grams=val_grams,
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Saved audit manifest -> {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
