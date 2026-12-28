"""Shared constants, download/streaming I/O, and leakage helpers for corpus expansion."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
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

REPO_ROOT = Path(__file__).resolve().parents[3]
_RLVR_SCRIPTS = str(REPO_ROOT / "scripts" / "rlvr")
if _RLVR_SCRIPTS not in sys.path:
    sys.path.insert(0, _RLVR_SCRIPTS)

import verifiers as V  # noqa: E402, F401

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
