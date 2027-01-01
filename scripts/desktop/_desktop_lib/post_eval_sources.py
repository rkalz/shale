"""RAG pack builders and code/math pair extractors for Wave 13 post-training packs."""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import warnings
from pathlib import Path
from typing import Dict, List, Set, Tuple

from _desktop_lib.post_eval_val import (
    AQUA_URL,
    AUTOGEN_RE,
    CALC_TAG_RE,
    DATA_DIR,
    DOM_DIR,
    GEO_STUB_RE,
    RAW_ADDON,
    RAW_DIR,
    REPO_ROOT,
    RLVR_DIR,
    norm_key,
    norm_prose,
    read_head_docs,
)


def write_rag_pack(path: Path, passages: List[str]) -> Dict[str, object]:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(passages) + "\n")
    sz = path.stat().st_size
    print(f"[RAG]   Wrote {path.name}: {len(passages)} passages ({sz / (1024*1024):.2f} MB)", flush=True)
    return {"path": str(path), "passages": len(passages), "bytes": sz}


def extract_clean_para(d: str, min_c: int, max_c: int) -> str:
    d = norm_prose(d)
    if len(d) < min_c:
        return ""
    if len(d) > max_c:
        cut = d.rfind(". ", min_c, max_c)
        if cut < min_c:
            cut = d.rfind(" ", min_c, max_c)
        if cut < min_c:
            return ""
        d = d[: cut + 1].strip()
    return d


def build_rag_packs(rng: random.Random) -> Dict[str, object]:
    import pyarrow.parquet as pq

    packs: Dict[str, object] = {}

    def _extract_wiki_secs(secs, out_paras):
        if not isinstance(secs, list):
            return
        for sc in secs:
            if not isinstance(sc, dict):
                continue
            parts = sc.get("has_parts") or []
            for p in parts:
                if isinstance(p, dict):
                    t = p.get("type", "")
                    val = p.get("value") or ""
                    if t == "paragraph" and isinstance(val, str) and len(val.strip()) >= 80:
                        out_paras.append(val.strip())
                    elif t == "section" and isinstance(p.get("has_parts"), list):
                        _extract_wiki_secs([p], out_paras)

    wiki_pass: List[str] = []
    wiki_bytes = 0
    wiki_cap = 4_000_000
    w_pq = RAW_DIR / "enwiki26_0.parquet"
    if w_pq.exists():
        pf = pq.ParquetFile(w_pq)
        cols = [c for c in ["name", "abstract", "sections"] if c in pf.schema_arrow.names]
        for rg in range(pf.num_row_groups):
            if wiki_bytes >= wiki_cap:
                break
            tbl = pf.read_row_group(rg, columns=cols)
            names = tbl.column("name").to_pylist() if "name" in cols else [""] * tbl.num_rows
            abs_list = tbl.column("abstract").to_pylist() if "abstract" in cols else [""] * tbl.num_rows
            secs_list = tbl.column("sections").to_pylist() if "sections" in cols else [""] * tbl.num_rows
            for title, ab, sc_raw in zip(names, abs_list, secs_list):
                if wiki_bytes >= wiki_cap:
                    break
                paras: List[str] = []
                if ab and isinstance(ab, str) and len(ab.strip()) >= 120:
                    paras.append(ab.strip())
                elif sc_raw:
                    try:
                        secs = json.loads(sc_raw) if isinstance(sc_raw, str) else sc_raw
                        _extract_wiki_secs(secs, paras)
                    except Exception:
                        pass
                if not paras:
                    continue
                first_p = paras[0].replace("\r", "")
                if GEO_STUB_RE.search(first_p[:320]):
                    continue
                body = extract_clean_para(first_p, 140, 500)
                if not body:
                    continue
                hdr = f"[Wiki 2026: {str(title).strip()}] " if title else "[Wiki 2026] "
                item = hdr + body
                wiki_pass.append(item)
                wiki_bytes += len(item.encode("utf-8")) + 2
    packs["rag_wiki_2026.txt"] = write_rag_pack(DATA_DIR / "rag_wiki_2026.txt", wiki_pass)

    se_pass: List[str] = []
    se_bytes = 0
    se_cap = 3_500_000
    se_docs = read_head_docs(DOM_DIR / "03_stackexchange.txt", 35_000_000, 160, 4000)
    rng.shuffle(se_docs)
    for d in se_docs:
        if se_bytes >= se_cap:
            break
        if "```" in d or "def " in d or "function " in d or "SELECT " in d or len(d) >= 200:
            body = extract_clean_para(d, 160, 580)
            if not body:
                continue
            item = "[StackExchange] " + body
            se_pass.append(item)
            se_bytes += len(item.encode("utf-8")) + 2
    packs["rag_code_se.txt"] = write_rag_pack(DATA_DIR / "rag_code_se.txt", se_pass)

    stem_pass: List[str] = []
    stem_bytes = 0
    stem_cap = 2_500_000
    sciq_pq = RAW_ADDON / "sft_sciq.parquet"
    if sciq_pq.exists():
        tbl = pq.read_table(sciq_pq)
        cols = set(tbl.column_names)
        if "support" in cols and "question" in cols and "correct_answer" in cols:
            for q, a, sup in zip(
                tbl.column("question").to_pylist(),
                tbl.column("correct_answer").to_pylist(),
                tbl.column("support").to_pylist(),
            ):
                if stem_bytes >= 900_000:
                    break
                sp = extract_clean_para(str(sup or ""), 120, 480)
                if not sp:
                    continue
                item = f"[STEM SciQ] {norm_prose(str(q or ''))} Answer: {norm_prose(str(a or ''))}. {sp}"
                stem_pass.append(item)
                stem_bytes += len(item.encode("utf-8")) + 2
    oer_docs = read_head_docs(DOM_DIR / "05_textbooks_oer.txt", 25_000_000, 180, 4000)
    rng.shuffle(oer_docs)
    for d in oer_docs:
        if stem_bytes >= stem_cap:
            break
        body = extract_clean_para(d, 160, 520)
        if not body:
            continue
        item = "[STEM OER] " + body
        stem_pass.append(item)
        stem_bytes += len(item.encode("utf-8")) + 2
    packs["rag_stem_oer.txt"] = write_rag_pack(DATA_DIR / "rag_stem_oer.txt", stem_pass)

    how_pass: List[str] = []
    how_bytes = 0
    how_cap = 2_500_000
    how_docs = read_head_docs(DOM_DIR / "09_everyday_howto.txt", 25_000_000, 180, 4000)
    rng.shuffle(how_docs)
    for d in how_docs:
        if how_bytes >= how_cap:
            break
        if GEO_STUB_RE.search(d[:250]):
            continue
        body = extract_clean_para(d, 150, 500)
        if not body:
            continue
        item = "[How-To] " + body
        how_pass.append(item)
        how_bytes += len(item.encode("utf-8")) + 2
    packs["rag_howto.txt"] = write_rag_pack(DATA_DIR / "rag_howto.txt", how_pass)

    doc_pass: List[str] = []
    for rel in ["README.md", "docs/MODEL-ARCHITECTURE.md", "docs/SIL-FORMAT.md", "docs/PORTING-PLAYBOOK.md"]:
        dp = REPO_ROOT / rel
        if not dp.exists():
            continue
        txt = dp.read_text(encoding="utf-8", errors="ignore").replace("\r", "")
        for blk in txt.split("\n\n"):
            b = norm_prose(blk)
            if len(b) < 90 or b.startswith("```"):
                continue
            b = extract_clean_para(b, 90, 520)
            if b:
                doc_pass.append(f"[Shale Docs: {dp.name}] {b}")
    packs["rag_shale_docs.txt"] = write_rag_pack(DATA_DIR / "rag_shale_docs.txt", doc_pass)
    return packs


def extract_python_docstring_pairs(
    max_pairs: int, rng: random.Random, excl_prompts: Set[str]
) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    import pyarrow.parquet as pq

    pairs: List[str] = []
    orpo_src: List[Tuple[str, str, str]] = []

    def process_source(src: str):
        if len(pairs) >= max_pairs:
            return
        if not src or len(src) > 30000 or AUTOGEN_RE.search(src[:400]):
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(src)
        except Exception:
            return
        lines = src.splitlines()
        for node in tree.body:
            if len(pairs) >= max_pairs:
                break
            if not isinstance(node, ast.FunctionDef):
                continue
            if node.name.startswith("_") or not node.body:
                continue
            doc = ast.get_docstring(node)
            if not doc or len(doc) < 28 or len(doc) > 500:
                continue
            if not node.end_lineno or not node.lineno:
                continue
            n_lines = node.end_lineno - node.lineno + 1
            if n_lines < 4 or n_lines > 42:
                continue
            first_stmt = node.body[0]
            if not (isinstance(first_stmt, ast.Expr) and isinstance(first_stmt.value, ast.Constant)):
                continue
            def_lines = lines[node.lineno - 1 : first_stmt.lineno - 1]
            body_lines = lines[first_stmt.end_lineno : node.end_lineno]
            code = "\n".join(def_lines + body_lines).rstrip()
            if len(code) < 50 or len(code) > 1400:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    ast.parse(code)
            except Exception:
                continue
            doc_clean = re.sub(r"\s+", " ", doc.strip())
            if norm_key(doc_clean) in excl_prompts:
                continue
            args = [a.arg for a in node.args.args]
            sig = f"{node.name}({', '.join(args)})"
            py_templates = (
                f"Write a Python function `{sig}` that does the following: {doc_clean}\nReturn only valid Python code.",
                f"Implement `{sig}` in Python to handle this: {doc_clean}",
                f"Show a clean Python implementation of `{sig}`: {doc_clean}",
                f"Can you write Python code for `{sig}`? Spec: {doc_clean}",
                f"Define the Python function `{sig}` so that it satisfies: {doc_clean}",
            )
            prompt = py_templates[len(pairs) % len(py_templates)]
            pairs.append(f"User: {prompt}\nAssistant: ```python\n{code}\n```")
            if len(orpo_src) < 1800:
                bad_code = "\n".join(def_lines) + "\n    pass  # missing implementation"
                orpo_src.append((prompt, f"```python\n{code}\n```", f"Sure! Here is a high-level summary instead of code: {doc_clean}\n```python\n{bad_code}\n```"))

    sp = RAW_DIR / "stack_python.json"
    if sp.exists():
        with sp.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if len(pairs) >= max_pairs:
                    break
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                process_source(obj.get("content") or "")

    cp = RAW_DIR / "codeparrot_0.parquet"
    if len(pairs) < max_pairs and cp.exists():
        pf = pq.ParquetFile(cp)
        for rg in range(min(pf.num_row_groups, 12)):
            if len(pairs) >= max_pairs:
                break
            tbl = pf.read_row_group(rg, columns=["content"])
            for src in tbl.column("content").to_pylist():
                if len(pairs) >= max_pairs:
                    break
                process_source(src or "")

    rng.shuffle(pairs)
    rng.shuffle(orpo_src)
    print(f"[CODE]  Extracted {len(pairs)} AST-verified Python docstring->fn synthesis pairs", flush=True)
    return pairs, orpo_src


def extract_multilang_doc_pairs(max_pairs: int, rng: random.Random) -> List[str]:
    pairs: List[str] = []
    specs = [
        ("stack_c.json", "C", re.compile(r"/\*\s*([^*]{28,280}?)\*/\s*\n([a-zA-Z_][\w\s\*]{2,80}\([^;{]{0,120}\)\s*\{(?:[^{}]|\{[^{}]*\}){20,900}\})", re.S)),
        ("stack_cpp.json", "C++", re.compile(r"//\s*([^\n]{24,200})\n([a-zA-Z_][\w:<>\s\*&]{2,80}\([^;{]{0,120}\)\s*(?:const\s*)?\{(?:[^{}]|\{[^{}]*\}){20,900}\})", re.S)),
        ("stack_rust.json", "Rust", re.compile(r"///\s*([^\n]{24,220})\n((?:pub\s+)?fn\s+[a-zA-Z_][\w<>]*\([^;{]{0,120}\)[^{]*\{(?:[^{}]|\{[^{}]*\}){20,900}\})", re.S)),
        ("stack_javascript.json", "JavaScript", re.compile(r"/\*\*?\s*([^*]{24,240}?)\*/\s*\n((?:export\s+)?(?:async\s+)?function\s+[a-zA-Z_]\w*\([^;{]{0,120}\)\s*\{(?:[^{}]|\{[^{}]*\}){20,900}\})", re.S)),
        ("stack_go.json", "Go", re.compile(r"//\s*([^\n]{24,220})\n(func\s+(?:\([^)]+\)\s+)?[a-zA-Z_]\w*\([^;{]{0,120}\)[^{]*\{(?:[^{}]|\{[^{}]*\}){20,900}\})", re.S)),
        ("stack_sql.json", "SQL", re.compile(r"--\s*([^\n]{24,220})\n((?:CREATE|SELECT|WITH)\b[\s\S]{30,700}?;)", re.I)),
    ]
    per_lang = max_pairs // len(specs) + 80
    for fn, lang, pat in specs:
        p = RAW_DIR / fn
        if not p.exists():
            continue
        got = 0
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if got >= per_lang:
                    break
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                code = (obj.get("content") or "").replace("\r", "")
                if len(code) < 100 or AUTOGEN_RE.search(code[:400]):
                    continue
                for m in pat.finditer(code[:12000]):
                    doc = re.sub(r"^\s*[\*\/]+\s*", "", m.group(1), flags=re.M)
                    doc = re.sub(r"\s+", " ", doc).strip()
                    body = m.group(2).strip()
                    if 24 <= len(doc) <= 260 and 45 <= len(body) <= 1100:
                        ml_templates = (
                            f"Implement this in {lang}: {doc}",
                            f"How would you write {lang} code for this? {doc}",
                            f"Show a clean {lang} implementation for the following: {doc}",
                            f"Can you write a {lang} function that handles: {doc}",
                            f"In {lang}, write code matching this description: {doc}",
                            f"Give me a concise {lang} example to accomplish: {doc}",
                            f"Write {lang} code to accomplish this task: {doc}",
                        )
                        u_prompt = ml_templates[len(pairs) % len(ml_templates)]
                        pairs.append(
                            f"User: {u_prompt}\n"
                            f"Assistant: ```{lang.lower()}\n{body}\n```"
                        )
                        got += 1
                        break
    rng.shuffle(pairs)
    pairs = pairs[:max_pairs]
    print(f"[CODE]  Extracted {len(pairs)} multi-language doc->code pairs", flush=True)
    return pairs


def load_mbpp_train_anchors(excl_prompts: Set[str]) -> Tuple[List[str], List[Tuple[str, str, str]]]:
    sft_pairs: List[str] = []
    orpo_pairs: List[Tuple[str, str, str]] = []
    p = RLVR_DIR / "mbpp_train.jsonl"
    if not p.exists():
        return sft_pairs, orpo_pairs
    phrasings = [
        "Write a Python function to solve the following task. Return only valid Python code.",
        "Implement the requested Python function cleanly in a ```python code block.",
        "Solve this programming task in Python and return only the function code.",
        "Create a Python function matching the task and example test below.",
    ]
    skipped_overlap = 0
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        pr_raw = obj.get("prompt", "").strip()
        if norm_key(pr_raw) in excl_prompts:
            skipped_overlap += 1
            continue
        code = (obj.get("reference_code") or "").strip()
        if not code:
            continue
        tests = obj.get("test_list") or []
        hint = f"\nExample test: {tests[0]}" if tests else ""
        for lead in phrasings:
            u = f"{lead}\n\n{pr_raw}{hint}"
            sft_pairs.append(f"User: {u}\nAssistant: ```python\n{code}\n```")
        bad = "```python\ndef placeholder():\n    return None\n```"
        u0 = f"{phrasings[0]}\n\n{pr_raw}{hint}"
        orpo_pairs.append((u0, f"```python\n{code}\n```", bad))
    print(f"[CODE]  MBPP-train disjoint anchors: {len(sft_pairs)} SFT (4x phrased), {len(orpo_pairs)} ORPO (skipped_test_overlap={skipped_overlap})", flush=True)
    return sft_pairs, orpo_pairs


def build_aqua_rat_pairs(max_pairs: int, rng: random.Random) -> List[str]:
    import pyarrow.parquet as pq

    ap = RAW_ADDON / "aqua_rat_train.parquet"
    if not ap.exists() or ap.stat().st_size < 1_000_000:
        print(f"[MATH]  Downloading deepmind/aqua_rat -> {ap} ...", flush=True)
        rc = subprocess.run(["curl", "-fL", "--retry", "2", "-m", "90", "-o", str(ap), AQUA_URL], check=False).returncode
        if rc != 0 or not ap.exists() or ap.stat().st_size < 1_000_000:
            print("[MATH]  AQuA-RAT download unavailable; continuing with GSM8K + SE math.", flush=True)
            if ap.exists() and ap.stat().st_size < 1_000_000:
                ap.unlink()
            return []
    out: List[str] = []
    tbl = pq.read_table(ap, columns=["question", "options", "rationale", "correct"])
    qs = tbl.column("question").to_pylist()
    opts_col = tbl.column("options").to_pylist()
    rats = tbl.column("rationale").to_pylist()
    corrs = tbl.column("correct").to_pylist()
    idxs = list(range(len(qs)))
    rng.shuffle(idxs)
    for i in idxs:
        if len(out) >= max_pairs:
            break
        q = norm_prose(str(qs[i] or ""))
        rat = norm_prose(CALC_TAG_RE.sub("", str(rats[i] or "")))
        corr = str(corrs[i] or "").strip().upper()
        opts = opts_col[i] or []
        if not q or not rat or len(rat) < 60 or len(rat) > 1400 or len(q) > 700:
            continue
        ans_val = ""
        for o in opts:
            os_ = str(o).strip()
            if os_.startswith(f"{corr})") or os_.startswith(f"{corr} )"):
                ans_val = os_.split(")", 1)[1].strip()
                break
        if not ans_val:
            continue
        opts_str = " | ".join(str(o).strip() for o in opts[:5])
        out.append(f"User: Solve this math problem step by step.\n\n{q}\nOptions: {opts_str}\nAssistant: {rat}\n#### {ans_val}")
    print(f"[MATH]  AQuA-RAT human rationales kept: {len(out)}", flush=True)
    return out
