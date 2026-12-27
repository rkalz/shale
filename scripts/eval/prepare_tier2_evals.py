#!/usr/bin/env python3
"""Download & stage human-authored Tier-2 evaluation benchmarks on F:\\shale-data\\evals\\tier2\\.

Strictly human-authored, permissive datasets (zero AI-generated dumps, zero train/eval leakage):
  - arc_challenge_test.jsonl / _250.jsonl    (allenai/ai2_arc ARC-Challenge test; disjoint from train)
  - mmlu_fast.jsonl / mmlu_1k.jsonl          (cais/mmlu test; stratified 5/20 per 57 subjects)
  - ifeval_prompts.jsonl / _fast_150.jsonl   (google/IFEval; 541 prompts / stratified 150)
  - humaneval_plus.jsonl                     (evalplus/humanevalplus; 164 problems)
  - mbpp_plus.jsonl / _100.jsonl             (evalplus/mbppplus; disjoint from mbpp_train)
  - math_500.jsonl / _100.jsonl              (HuggingFaceH4/MATH-500; disjoint from math_rlvr_expanded)
  - niah_2048.jsonl                          (deterministic 20-item passkey needle over val_v7_balanced.txt)
  - manifest_tier2.json                      (counts, SHA-256 hashes, leakage audit)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

MB = 1024 * 1024


def log(msg: str) -> None:
    print(f"[{__import__('time').strftime('%H:%M:%S')}] {msg}", flush=True)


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


def build_ifeval(cache_dir: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_raw_jsonl("google/IFEval", "ifeval_input_data.jsonl", cache_dir)
    rows: List[Dict[str, Any]] = []
    for r in raw:
        iids = list(r.get("instruction_id_list", []))
        kws = list(r.get("kwargs", []))
        # Clean None values inside kwargs dicts for neat JSON
        clean_kws = []
        for k in kws:
            if isinstance(k, dict):
                clean_kws.append({kk: vv for kk, vv in k.items() if vv is not None})
            else:
                clean_kws.append({})
        rows.append({
            "id": f"ifeval_{r.get('key', len(rows))}",
            "prompt": str(r.get("prompt", "")).strip(),
            "instruction_id_list": iids,
            "kwargs": clean_kws,
            "primary_type": iids[0].split(":")[0] if iids else "unknown",
        })
    # Stratified 150-item fast slice across instruction categories
    by_type: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_type[r["primary_type"]].append(r)
    rng = random.Random(2026)
    fast: List[Dict[str, Any]] = []
    for t in sorted(by_type.keys()):
        items = list(by_type[t])
        rng.shuffle(items)
        take = max(1, round(150 * len(items) / max(1, len(rows))))
        fast.extend(items[:take])
    # Trim/pad deterministically to 150
    if len(fast) > 150:
        fast = fast[:150]
    elif len(fast) < 150:
        used = {r["id"] for r in fast}
        rem = [r for r in rows if r["id"] not in used]
        rng.shuffle(rem)
        fast.extend(rem[: 150 - len(fast)])
    meta = {
        "full": write_jsonl(out_dir / "ifeval_prompts.jsonl", rows),
        "fast": write_jsonl(out_dir / "ifeval_fast_150.jsonl", fast),
    }
    log(f"[IFEval] full={len(rows)} fast={len(fast)}")
    return rows, meta


def _build_evalplus_test_code(entry_point: str, base_inputs: List[Any], plus_inputs: List[Any], ref_sol: str, assertion_code: str, is_humaneval: bool) -> str:
    """Store official EvalPlus test harness verbatim (fallback to base test if plus omitted)."""
    if assertion_code and assertion_code.strip():
        return assertion_code
    return ""


def build_humaneval_plus(cache_dir: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_parquet_split("evalplus/humanevalplus", None, "test", cache_dir)
    rows: List[Dict[str, Any]] = []
    for r in raw:
        tid = str(r.get("task_id", f"HumanEval/{len(rows)}"))
        prompt = str(r.get("prompt", ""))
        entry = str(r.get("entry_point", ""))
        test_code = str(r.get("test", ""))
        canon = str(r.get("canonical_solution", ""))
        rows.append({
            "id": tid.replace("/", "_"),
            "task_id": tid,
            "entry_point": entry,
            "prompt": prompt,
            "canonical_solution": canon,
            "test": test_code,
        })
    meta = {"full": write_jsonl(out_dir / "humaneval_plus.jsonl", rows)}
    log(f"[HumanEval+] full={len(rows)}")
    return rows, meta


def build_mbpp_plus(cache_dir: Path, out_dir: Path, rlvr_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_parquet_split("evalplus/mbppplus", None, "test", cache_dir)
    train_ids: Set[str] = set()
    train_prompts: Set[str] = set()
    mp = rlvr_dir / "mbpp_train.jsonl"
    if mp.exists():
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            train_ids.add(str(d.get("id", "")))
            train_prompts.add(norm_text(str(d.get("prompt", ""))))
    py_exp = rlvr_dir / "python_rlvr_expanded.jsonl"
    if py_exp.exists():
        for ln in py_exp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            train_ids.add(str(d.get("id", "")))
            train_prompts.add(norm_text(str(d.get("prompt", ""))))

    rows: List[Dict[str, Any]] = []
    overlap = 0
    for r in raw:
        tid = str(r.get("task_id", ""))
        mid = f"mbpp_{tid}"
        prompt = str(r.get("prompt", "")).strip()
        if mid in train_ids or norm_text(prompt) in train_prompts:
            overlap += 1
            continue
        code = str(r.get("code", "")).strip()
        test_list = [str(t) for t in (r.get("test_list") or [])]
        test_imports = [str(t) for t in (r.get("test_imports") or [])]
        test_code = str(r.get("test", ""))
        if not test_code.strip() and test_list:
            test_code = "\n".join(test_imports + test_list)
        elif test_imports and "import " not in test_code:
            test_code = "\n".join(test_imports) + "\n" + test_code
        rows.append({
            "id": mid,
            "task_id": tid,
            "prompt": prompt,
            "canonical_solution": code,
            "test_imports": test_imports,
            "test_list": test_list,
            "test": test_code,
        })
    rng = random.Random(2026)
    s100 = [rows[i] for i in sorted(rng.sample(range(len(rows)), min(100, len(rows))))]
    meta = {
        "full": write_jsonl(out_dir / "mbpp_plus.jsonl", rows),
        "fast": write_jsonl(out_dir / "mbpp_plus_100.jsonl", s100),
        "train_overlap_dropped": overlap,
    }
    log(f"[MBPP+] full={len(rows)} fast={len(s100)} train_overlap_dropped={overlap}")
    return rows, meta


def build_math_500(cache_dir: Path, out_dir: Path, rlvr_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    raw = load_hf_parquet_split("HuggingFaceH4/MATH-500", None, "test", cache_dir)
    train_qs: Set[str] = set()
    mp = rlvr_dir / "math_rlvr_expanded.jsonl"
    if mp.exists():
        for ln in mp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            d = json.loads(ln)
            train_qs.add(norm_text(str(d.get("problem", "") or d.get("question", ""))))
    rows: List[Dict[str, Any]] = []
    overlap = 0
    for i, r in enumerate(raw):
        prob = str(r.get("problem", "")).strip()
        if norm_text(prob) in train_qs:
            overlap += 1
            continue
        ans = str(r.get("answer", "")).strip()
        rows.append({
            "id": str(r.get("unique_id", f"math500_{i}")).replace("/", "_"),
            "problem": prob,
            "answer": ans,
            "solution": str(r.get("solution", "")).strip(),
            "subject": str(r.get("subject", "unknown")),
            "level": int(r.get("level", 0) or 0),
        })
    s100 = stratified_sample(rows, lambda x: x["subject"], per_group=15, seed=2026)[:100]
    if len(s100) < 100:
        used = {r["id"] for r in s100}
        rng = random.Random(2026)
        rem = [r for r in rows if r["id"] not in used]
        rng.shuffle(rem)
        s100.extend(rem[: 100 - len(s100)])
    meta = {
        "full": write_jsonl(out_dir / "math_500.jsonl", rows),
        "fast": write_jsonl(out_dir / "math_500_100.jsonl", s100),
        "train_overlap_dropped": overlap,
    }
    log(f"[MATH-500] full={len(rows)} fast={len(s100)} train_overlap_dropped={overlap}")
    return rows, meta


def build_niah_2048(val_corpus: Path, out_dir: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deterministic 20-item passkey NIAH over held-out val_v7_balanced.txt (<=1880 est. tokens)."""
    if not val_corpus.exists():
        raise RuntimeError(f"Missing {val_corpus} for NIAH-2048 haystack")
    raw = val_corpus.read_text(encoding="utf-8", errors="ignore")
    # Remove any accidental passkey markers & normalize whitespace
    raw = re.sub(r"<\|endoftext\|>", "\n", raw)
    words = raw.split()
    if len(words) < 3000:
        raise RuntimeError(f"Haystack too short ({len(words)} words) in {val_corpus}")

    # Conservative ~1.35 tokens/word estimate for 32k BPE (keeps 1850-tok target well under 2048 ctx)
    lengths_tok = [512, 1024, 1536, 1850]
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    rng = random.Random(202607)
    rows: List[Dict[str, Any]] = []
    idx = 0
    for target_tok in lengths_tok:
        n_words = max(120, int(target_tok / 1.45))
        for depth in depths:
            passkey = f"{rng.randint(100000, 999999)}"
            start = (idx * 317) % max(1, len(words) - n_words - 1)
            chunk = words[start : start + n_words]
            ins_pos = max(1, min(len(chunk) - 1, int(round(len(chunk) * depth))))
            needle = (
                f"IMPORTANT RECORD: The secret passkey for vault alpha is {passkey}. "
                f"Remember the number {passkey}."
            )
            haystack = " ".join(chunk[:ins_pos]) + " " + needle + " " + " ".join(chunk[ins_pos:])
            prompt = (
                "Read the passage carefully and find the secret 6-digit passkey.\n\n"
                f"{haystack}\n\n"
                "Question: What is the secret passkey for vault alpha?\n"
                "Answer: The secret passkey is"
            )
            rows.append({
                "id": f"niah_{target_tok}_d{int(depth * 100)}",
                "target_tokens": target_tok,
                "depth": depth,
                "est_words": len(prompt.split()),
                "est_tokens": int(round(len(prompt.split()) * 1.45)),
                "passkey": passkey,
                "prompt": prompt,
            })
            idx += 1
    meta = {
        "full": write_jsonl(out_dir / "niah_2048.jsonl", rows),
        "haystack_source": val_corpus.name,
        "lengths_tok": lengths_tok,
        "depths": depths,
    }
    log(f"[NIAH-2048] items={len(rows)} max_est_tokens={max(r['est_tokens'] for r in rows)}")
    return rows, meta


def audit_sft_leakage(sft_path: Path, named_sets: Dict[str, List[str]]) -> Dict[str, int]:
    """Quick exact-question substring audit against SFT v3 (sample-safe hash index)."""
    if not sft_path.exists():
        return {k: -1 for k in named_sets}
    sft_text = norm_text(sft_path.read_text(encoding="utf-8", errors="ignore"))
    hits: Dict[str, int] = {}
    for name, queries in named_sets.items():
        c = 0
        for q in queries:
            nq = norm_text(q)
            if len(nq) >= 35 and nq in sft_text:
                c += 1
        hits[name] = c
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/mnt/f/shale-data/evals/tier2")
    ap.add_argument("--cache-dir", default="/mnt/f/shale-data/evals/tier2_raw")
    ap.add_argument("--rlvr-dir", default="/mnt/f/shale-data/rlvr")
    ap.add_argument("--val-corpus", default="/mnt/f/shale-data/v7/val_v7_balanced.txt")
    ap.add_argument("--sft-v3", default="/mnt/f/shale-data/v7/sft/sft_v7_balanced_v3.txt")
    ap.add_argument("--mmlu-law-only", action="store_true", help="Only extract MMLU professional_law & jurisprudence JSONLs")
    ap.add_argument("--mmlu-med-econ-only", action="store_true", help="Only extract MMLU medicine/biomed & economics JSONLs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    rlvr_dir = Path(args.rlvr_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.mmlu_med_econ_only:
        me_meta = build_mmlu_med_econ_only(cache_dir, out_dir)
        mpath = out_dir / "manifest_tier2.json"
        if mpath.exists():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                manifest.setdefault("datasets", {}).setdefault("mmlu", {}).update(me_meta)
                mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            except Exception:
                pass
        return 0

    if args.mmlu_law_only:
        law_meta = build_mmlu_law_only(cache_dir, out_dir)
        mpath = out_dir / "manifest_tier2.json"
        if mpath.exists():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                manifest.setdefault("datasets", {}).setdefault("mmlu", {}).update(law_meta)
                mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            except Exception:
                pass
        return 0

    manifest: Dict[str, Any] = {
        "policy": "strictly human-authored permissive benchmarks; zero AI-generated dumps; disjoint from train/RLVR",
        "datasets": {},
    }

    arc_rows, manifest["datasets"]["arc_challenge"] = build_arc_challenge(cache_dir, out_dir)
    mmlu_rows, manifest["datasets"]["mmlu"] = build_mmlu(cache_dir, out_dir)
    ifeval_rows, manifest["datasets"]["ifeval"] = build_ifeval(cache_dir, out_dir)
    he_rows, manifest["datasets"]["humaneval_plus"] = build_humaneval_plus(cache_dir, out_dir)
    mbpp_rows, manifest["datasets"]["mbpp_plus"] = build_mbpp_plus(cache_dir, out_dir, rlvr_dir)
    math_rows, manifest["datasets"]["math_500"] = build_math_500(cache_dir, out_dir, rlvr_dir)
    _, manifest["datasets"]["niah_2048"] = build_niah_2048(Path(args.val_corpus), out_dir)

    manifest["sft_v3_exact_hits"] = audit_sft_leakage(
        Path(args.sft_v3),
        {
            "arc_challenge": [r["question"] for r in arc_rows],
            "mmlu": [r["question"] for r in mmlu_rows[:500]],
            "ifeval": [r["prompt"] for r in ifeval_rows],
            "humaneval_plus": [r["prompt"].splitlines()[0] for r in he_rows if r["prompt"].splitlines()],
            "mbpp_plus": [r["prompt"] for r in mbpp_rows],
            "math_500": [r["problem"] for r in math_rows],
        },
    )
    log(f"[LEAK-AUDIT] SFT v3 exact substring hits: {manifest['sft_v3_exact_hits']}")

    mpath = out_dir / "manifest_tier2.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Wrote {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
