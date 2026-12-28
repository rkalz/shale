"""Python and math RLVR/SFT dataset expansion builders for Shale v7."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set

from _desktop_lib.corpus_exp_io import (
    MB,
    RAW_EXP,
    RLVR_DIR,
    SFT_DIR,
    V,
    clean_math_solution,
    download_file,
    extract_boxed,
    hf_parquet_urls,
    is_leaked,
    iter_compressed_jsonl,
    log,
    norm_key,
    read_parquet_rows,
)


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
