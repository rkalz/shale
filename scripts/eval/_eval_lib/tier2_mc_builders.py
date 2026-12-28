"""Shared I/O and multiple-choice dataset builders for Tier-2 evaluation staging."""

from __future__ import annotations

import collections
import hashlib
import json
import random
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MB = 1024 * 1024


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(MB)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return {
        "file": path.name,
        "count": len(rows),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def fetch_json_url(url: str, timeout: int = 45) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "shale-tier2-prep/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    part = dst.with_name(dst.name + ".part")
    if part.exists():
        part.unlink()
    try:
        rc = subprocess.run(
            [
                "aria2c", "-x", "8", "-s", "8", "-k", "1M",
                "--allow-overwrite=true", "--summary-interval=0", "--console-log-level=warn",
                "-d", str(part.parent), "-o", part.name, url,
            ],
            check=False,
        ).returncode
        if rc == 0 and part.exists() and part.stat().st_size > 0:
            part.replace(dst)
            return dst
    except FileNotFoundError:
        pass
    req = urllib.request.Request(url, headers={"User-Agent": "shale-tier2-prep/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
        while True:
            ch = resp.read(MB)
            if not ch:
                break
            out.write(ch)
    part.replace(dst)
    return dst


def load_hf_parquet_split(repo: str, config: Optional[str], split: str, cache_dir: Path) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq  # type: ignore

    url = f"https://datasets-server.huggingface.co/parquet?dataset={repo}"
    if config:
        url += f"&config={config}"
    meta = fetch_json_url(url)
    pfiles = [
        pf for pf in meta.get("parquet_files", [])
        if pf.get("split") == split and (not config or pf.get("config") == config)
    ]
    if not pfiles:
        raise RuntimeError(f"No parquet files for {repo} ({config}) split={split}")
    rows: List[Dict[str, Any]] = []
    for idx, pf in enumerate(pfiles):
        fname = f"{repo.replace('/', '_')}_{config or 'default'}_{split}_{idx}.parquet"
        dst = download_file(pf["url"], cache_dir / fname)
        table = pq.read_table(dst)
        rows.extend(table.to_pylist())
    return rows


def load_hf_raw_jsonl(repo: str, rel_path: str, cache_dir: Path) -> List[Dict[str, Any]]:
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}"
    fname = f"{repo.replace('/', '_')}_{rel_path.replace('/', '_')}"
    dst = download_file(url, cache_dir / fname)
    rows: List[Dict[str, Any]] = []
    with dst.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_sample(rows: List[Dict[str, Any]], key_fn, per_group: int, seed: int) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        groups[str(key_fn(r))].append(r)
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for g in sorted(groups.keys()):
        items = list(groups[g])
        rng.shuffle(items)
        out.extend(items[:per_group])
    return out


def build_arc_challenge(cache_dir: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw_test = load_hf_parquet_split("allenai/ai2_arc", "ARC-Challenge", "test", cache_dir)
    raw_train = load_hf_parquet_split("allenai/ai2_arc", "ARC-Challenge", "train", cache_dir)
    train_qs = {norm_text(r.get("question", "")) for r in raw_train}
    rows: List[Dict[str, Any]] = []
    overlap = 0
    for r in raw_test:
        q = str(r.get("question", "")).strip()
        if norm_text(q) in train_qs:
            overlap += 1
            continue
        choices = r.get("choices", {})
        labels = list(choices.get("label", []))
        texts = [str(x).strip() for x in choices.get("text", [])]
        ak = str(r.get("answerKey", "")).strip()
        if ak not in labels or len(texts) < 2:
            continue
        gold_idx = labels.index(ak)
        rows.append({
            "id": str(r.get("id", f"arc_c_{len(rows)}")),
            "question": q,
            "prompt": f"Question: {q}\nAnswer:",
            "choices": texts,
            "gold_idx": gold_idx,
        })
    rng = random.Random(2026)
    s250 = [rows[i] for i in sorted(rng.sample(range(len(rows)), min(250, len(rows))))]
    meta = {
        "full": write_jsonl(out_dir / "arc_challenge_test.jsonl", rows),
        "fast": write_jsonl(out_dir / "arc_challenge_test_250.jsonl", s250),
        "train_overlap_dropped": overlap,
    }
    log(f"[ARC-C] full={len(rows)} fast={len(s250)} train_overlap_dropped={overlap}")
    return rows, meta


def build_mmlu(cache_dir: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_parquet_split("cais/mmlu", "all", "test", cache_dir)
    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(raw):
        q = str(r.get("question", "")).strip()
        choices = [str(c).strip() for c in r.get("choices", [])]
        ans = int(r.get("answer", -1))
        subj = str(r.get("subject", "unknown")).strip()
        if not q or len(choices) != 4 or not (0 <= ans < 4):
            continue
        rows.append({
            "id": f"mmlu_{subj}_{i}",
            "subject": subj,
            "question": q,
            "prompt": f"Subject: {subj.replace('_', ' ')}\nQuestion: {q}\nAnswer:",
            "choices": choices,
            "gold_idx": ans,
        })
    fast = stratified_sample(rows, lambda x: x["subject"], per_group=5, seed=2026)
    s1k = stratified_sample(rows, lambda x: x["subject"], per_group=20, seed=2027)
    astro_rows = [r for r in rows if r["subject"] == "astronomy"]
    prehist_rows = [r for r in rows if r["subject"] == "prehistory"]
    ee_rows = [r for r in rows if r["subject"] == "electrical_engineering"]
    cs_rows = [r for r in rows if r["subject"] == "college_computer_science"]
    sec_rows = [r for r in rows if r["subject"] == "computer_security"]
    alg_rows = [r for r in rows if r["subject"] == "abstract_algebra"]
    cmath_rows = [r for r in rows if r["subject"] == "college_mathematics"]
    flogic_rows = [r for r in rows if r["subject"] == "formal_logic"]
    phil_rows = [r for r in rows if r["subject"] == "philosophy"]
    mdisp_rows = [r for r in rows if r["subject"] == "moral_disputes"]
    mscen_rows = [r for r in rows if r["subject"] == "moral_scenarios"]
    lfall_rows = [r for r in rows if r["subject"] == "logical_fallacies"]
    wrel_rows = [r for r in rows if r["subject"] == "world_religions"]
    pro_law_rows = [r for r in rows if r["subject"] == "professional_law"]
    pro_law_fast = stratified_sample(pro_law_rows, lambda x: x["gold_idx"], per_group=75, seed=2028)
    jurisp_rows = [r for r in rows if r["subject"] == "jurisprudence"]
    n_subj = len({r["subject"] for r in rows})
    meta = {
        "n_subjects": n_subj,
        "total_available": len(rows),
        "fast": write_jsonl(out_dir / "mmlu_fast.jsonl", fast),
        "full": write_jsonl(out_dir / "mmlu_1k.jsonl", s1k),
        "astronomy": write_jsonl(out_dir / "mmlu_astronomy.jsonl", astro_rows),
        "prehistory": write_jsonl(out_dir / "mmlu_prehistory.jsonl", prehist_rows),
        "electrical_engineering": write_jsonl(out_dir / "mmlu_electrical_engineering.jsonl", ee_rows),
        "college_cs": write_jsonl(out_dir / "mmlu_college_cs.jsonl", cs_rows),
        "computer_security": write_jsonl(out_dir / "mmlu_computer_security.jsonl", sec_rows),
        "abstract_algebra": write_jsonl(out_dir / "mmlu_abstract_algebra.jsonl", alg_rows),
        "college_mathematics": write_jsonl(out_dir / "mmlu_college_mathematics.jsonl", cmath_rows),
        "formal_logic": write_jsonl(out_dir / "mmlu_formal_logic.jsonl", flogic_rows),
        "philosophy": write_jsonl(out_dir / "mmlu_philosophy.jsonl", phil_rows),
        "moral_disputes": write_jsonl(out_dir / "mmlu_moral_disputes.jsonl", mdisp_rows),
        "moral_scenarios": write_jsonl(out_dir / "mmlu_moral_scenarios.jsonl", mscen_rows),
        "logical_fallacies": write_jsonl(out_dir / "mmlu_logical_fallacies.jsonl", lfall_rows),
        "world_religions": write_jsonl(out_dir / "mmlu_world_religions.jsonl", wrel_rows),
        "professional_law": write_jsonl(out_dir / "mmlu_professional_law.jsonl", pro_law_rows),
        "professional_law_300": write_jsonl(out_dir / "mmlu_professional_law_300.jsonl", pro_law_fast),
        "jurisprudence": write_jsonl(out_dir / "mmlu_jurisprudence.jsonl", jurisp_rows),
    }
    log(f"[MMLU] subjects={n_subj} available={len(rows)} fast={len(fast)} 1k={len(s1k)} astronomy={len(astro_rows)} prehistory={len(prehist_rows)} ee={len(ee_rows)} cs={len(cs_rows)} sec={len(sec_rows)} alg={len(alg_rows)} cmath={len(cmath_rows)} flogic={len(flogic_rows)} phil={len(phil_rows)} mdisp={len(mdisp_rows)} mscen={len(mscen_rows)} lfall={len(lfall_rows)} wrel={len(wrel_rows)} pro_law={len(pro_law_rows)} pro_law_300={len(pro_law_fast)} jurisp={len(jurisp_rows)}")
    return rows, meta


def build_mmlu_law_only(cache_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Extract only MMLU professional_law & jurisprudence splits (prefers cached parquet)."""
    import pyarrow.parquet as pq  # type: ignore

    cached = sorted(cache_dir.glob("cais_mmlu_all_test_*.parquet"))
    raw: List[Dict[str, Any]] = []
    if cached:
        for p in cached:
            raw.extend(pq.read_table(p).to_pylist())
        log(f"[MMLU-LAW] Loaded {len(raw)} rows from {len(cached)} cached parquet file(s)")
    else:
        raw = load_hf_parquet_split("cais/mmlu", "all", "test", cache_dir)
    rows: List[Dict[str, Any]] = []
    for i, r in enumerate(raw):
        subj = str(r.get("subject", "unknown")).strip()
        if subj not in ("professional_law", "jurisprudence"):
            continue
        q = str(r.get("question", "")).strip()
        choices = [str(c).strip() for c in r.get("choices", [])]
        ans = int(r.get("answer", -1))
        if not q or len(choices) != 4 or not (0 <= ans < 4):
            continue
        rows.append({
            "id": f"mmlu_{subj}_{i}",
            "subject": subj,
            "question": q,
            "prompt": f"Subject: {subj.replace('_', ' ')}\nQuestion: {q}\nAnswer:",
            "choices": choices,
            "gold_idx": ans,
        })
    pro_law_rows = [r for r in rows if r["subject"] == "professional_law"]
    pro_law_fast = stratified_sample(pro_law_rows, lambda x: x["gold_idx"], per_group=75, seed=2028)
    jurisp_rows = [r for r in rows if r["subject"] == "jurisprudence"]
    meta = {
        "professional_law": write_jsonl(out_dir / "mmlu_professional_law.jsonl", pro_law_rows),
        "professional_law_300": write_jsonl(out_dir / "mmlu_professional_law_300.jsonl", pro_law_fast),
        "jurisprudence": write_jsonl(out_dir / "mmlu_jurisprudence.jsonl", jurisp_rows),
    }
    log(f"[MMLU-LAW] pro_law={len(pro_law_rows)} pro_law_300={len(pro_law_fast)} jurisprudence={len(jurisp_rows)}")
    return meta


def build_mmlu_med_econ_only(cache_dir: Path, out_dir: Path) -> Dict[str, Any]:
    """Extract MMLU medicine/biomed & economics splits from cached parquet."""
    import pyarrow.parquet as pq  # type: ignore

    cached = sorted(cache_dir.glob("cais_mmlu_all_test_*.parquet"))
    raw: List[Dict[str, Any]] = []
    if cached:
        for p in cached:
            raw.extend(pq.read_table(p).to_pylist())
        log(f"[MMLU-MED-ECON] Loaded {len(raw)} rows from {len(cached)} cached parquet file(s)")
    else:
        raw = load_hf_parquet_split("cais/mmlu", "all", "test", cache_dir)
    want = {
        "college_medicine", "clinical_knowledge", "anatomy", "virology",
        "econometrics", "high_school_macroeconomics",
    }
    by_subj: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for i, r in enumerate(raw):
        subj = str(r.get("subject", "unknown")).strip()
        if subj not in want:
            continue
        q = str(r.get("question", "")).strip()
        choices = [str(c).strip() for c in r.get("choices", [])]
        ans = int(r.get("answer", -1))
        if not q or len(choices) != 4 or not (0 <= ans < 4):
            continue
        by_subj[subj].append({
            "id": f"mmlu_{subj}_{i}",
            "subject": subj,
            "question": q,
            "prompt": f"Subject: {subj.replace('_', ' ')}\nQuestion: {q}\nAnswer:",
            "choices": choices,
            "gold_idx": ans,
        })
    macro_rows = by_subj["high_school_macroeconomics"]
    macro_fast = stratified_sample(macro_rows, lambda x: x["gold_idx"], per_group=50, seed=2029)
    meta = {
        "college_medicine": write_jsonl(out_dir / "mmlu_college_medicine.jsonl", by_subj["college_medicine"]),
        "clinical_knowledge": write_jsonl(out_dir / "mmlu_clinical_knowledge.jsonl", by_subj["clinical_knowledge"]),
        "anatomy": write_jsonl(out_dir / "mmlu_anatomy.jsonl", by_subj["anatomy"]),
        "virology": write_jsonl(out_dir / "mmlu_virology.jsonl", by_subj["virology"]),
        "econometrics": write_jsonl(out_dir / "mmlu_econometrics.jsonl", by_subj["econometrics"]),
        "macroeconomics": write_jsonl(out_dir / "mmlu_macroeconomics.jsonl", macro_rows),
        "macroeconomics_200": write_jsonl(out_dir / "mmlu_macroeconomics_200.jsonl", macro_fast),
    }
    log(
        f"[MMLU-MED-ECON] college_med={len(by_subj['college_medicine'])} "
        f"clinical={len(by_subj['clinical_knowledge'])} anatomy={len(by_subj['anatomy'])} "
        f"virology={len(by_subj['virology'])} econometrics={len(by_subj['econometrics'])} "
        f"macro={len(macro_rows)} macro_200={len(macro_fast)}"
    )
    return meta
