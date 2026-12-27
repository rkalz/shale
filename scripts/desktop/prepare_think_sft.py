#!/usr/bin/env python3
"""Build zero-distillation `<think>...</think>` cold-start SFT dataset (`sft_think_v1.txt`).

Strictly human-authored / programmatic sources (zero external LLM CoT distillation, zero eval/val leaks).
Every block uses `User: ...\\nAssistant: ...` with single `\\n` inside blocks (`\\n\\n` only between blocks).

Slices:
  1. Human GSM8K derivations (`gsm8k_train.jsonl`, target 2,000) — calculator annotations stripped.
  2. Human MATH derivations (`math_rlvr_expanded.jsonl`, target 1,200, len <= 1,400).
  3. Human AST-verified Python (`python_rlvr_expanded.jsonl`, target 600, len <= 1,000) — AST design plan.
  4. Programmatic `<think>` + `<python>` REPL traces (target 300) — executed live via sandboxed REPL.
  5. Honest abstention `<think>` (target 300) — clean-format unanswerable QA & impossible math.
  6. Non-thinking anchors (target 600) — short QA from `sft_v7_balanced_v5.txt` without `<think>`.

Outputs:
  - /mnt/f/shale-data/v7/sft/sft_think_v1.txt
  - /mnt/f/shale-data/v7/think_sft_manifest.json
"""

from __future__ import annotations

import ast
import json
import math
import random
import re
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "tools"))

import prepare_post_data as PP  # noqa: E402
import shale_python_repl as REPL  # noqa: E402

DATA_DIR = Path("/mnt/f/shale-data")
RLVR_DIR = DATA_DIR / "rlvr"
SFT_DIR = DATA_DIR / "v7" / "sft"
SFT_V5 = SFT_DIR / "sft_v7_balanced_v5.txt"
OUT_PATH = SFT_DIR / "sft_think_v1.txt"
OUT_MANIFEST = DATA_DIR / "v7" / "think_sft_manifest.json"

CALC_TAG_RE = re.compile(r"<<[^>\n]*>>")


def format_block(user: str, assistant: str) -> str:
    return f"User: {PP.one_nl(user)}\nAssistant: {PP.one_nl(assistant)}"


def build_gsm8k_think(
    rng: random.Random,
    exact: Set[str],
    shingles: Set[Tuple[str, ...]],
    target: int = 2000,
) -> List[str]:
    src = RLVR_DIR / "gsm8k_train.jsonl"
    with src.open("r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    rng.shuffle(rows)
    out: List[str] = []
    for row in rows:
        q = str(row.get("question", "")).strip()
        ans_txt = str(row.get("answer_text", "")).strip()
        gold = str(row.get("gold_number", "")).strip()
        if not q or not ans_txt or not gold:
            continue
        if PP.is_leaking(q, exact, shingles):
            continue
        reasoning = CALC_TAG_RE.sub("", ans_txt.split("####")[0]).strip()
        reasoning = PP.one_nl(reasoning)
        if len(reasoning) < 24 or len(reasoning) > 1400:
            continue
        user = (
            "Think step by step inside <think>...</think>, then solve this math word problem "
            f"and end with '#### <number>'.\n{q}"
        )
        asst = f"<think>\n{reasoning}\n</think>\nThe answer is {gold}.\n#### {gold}"
        out.append(format_block(user, asst))
        if len(out) >= target:
            break
    return out


def build_math_think(
    rng: random.Random,
    exact: Set[str],
    shingles: Set[Tuple[str, ...]],
    target: int = 1200,
) -> List[str]:
    src = RLVR_DIR / "math_rlvr_expanded.jsonl"
    with src.open("r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    rng.shuffle(rows)
    out: List[str] = []
    for row in rows:
        if not str(row.get("id", "")).startswith("math_"):
            continue
        q = str(row.get("question", "")).strip()
        ans_txt = str(row.get("answer_text", "")).strip()
        gold = str(row.get("gold_number", "")).strip()
        if not q or not ans_txt or not gold or len(ans_txt) > 1400 or len(q) > 900:
            continue
        if PP.is_leaking(q, exact, shingles):
            continue
        reasoning = PP.one_nl(ans_txt)
        if len(reasoning) < 24:
            continue
        user = (
            "Think step by step inside <think>...</think>, then solve this math problem "
            f"and end with '#### <number>'.\n{q}"
        )
        asst = f"<think>\n{reasoning}\n</think>\nThe answer is {gold}.\n#### {gold}"
        out.append(format_block(user, asst))
        if len(out) >= target:
            break
    return out


def build_python_think(
    rng: random.Random,
    exact: Set[str],
    shingles: Set[Tuple[str, ...]],
    target: int = 600,
) -> List[str]:
    src = RLVR_DIR / "python_rlvr_expanded.jsonl"
    with src.open("r", encoding="utf-8") as f:
        rows = [json.loads(ln) for ln in f if ln.strip()]
    rng.shuffle(rows)
    out: List[str] = []
    for row in rows:
        prompt = str(row.get("prompt", "")).strip()
        code = str(row.get("reference_code", "")).strip()
        tests = row.get("test_list") or []
        if not prompt or not code or not tests or len(code) > 1000 or len(prompt) > 800:
            continue
        if PP.is_leaking(prompt, exact, shingles):
            continue
        ok_ast, _ = REPL.check_repl_ast(code)
        if not ok_ast:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if not funcs:
            continue
        fn = funcs[-1]
        args = [a.arg for a in fn.args.args]
        sig = f"{fn.name}({', '.join(args)})"
        ex_test = str(tests[0]).strip()
        uses_loop = any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(fn))
        uses_comp = any(isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) for n in ast.walk(fn))
        uses_cond = any(isinstance(n, ast.If) for n in ast.walk(fn))
        plan_bits = [f"Define `{sig}` to solve the task."]
        if uses_comp:
            plan_bits.append("Use a comprehension for clean transformation.")
        elif uses_loop:
            plan_bits.append("Iterate over the input and accumulate the result.")
        if uses_cond:
            plan_bits.append("Handle conditional branches and edge cases carefully.")
        plan_bits.append(f"Check against example test: {ex_test}")
        plan_bits.append("Keep implementation safe and stdlib-only with no forbidden imports.")
        think = "\n".join(plan_bits)
        user = (
            "Think step by step inside <think>...</think>, then write only valid Python code "
            f"to solve the following task.\n{prompt}\nExample test: {ex_test}"
        )
        asst = f"<think>\n{think}\n</think>\n```python\n{code}\n```"
        out.append(format_block(user, asst))
        if len(out) >= target:
            break
    return out


def build_repl_think(
    rng: random.Random,
    exact: Set[str],
    shingles: Set[Tuple[str, ...]],
    target: int = 300,
) -> List[str]:
    out: List[str] = []
    seen_q: Set[str] = set()
    attempts = 0
    while len(out) < target and attempts < target * 10:
        attempts += 1
        kind = attempts % 6
        if kind == 0:
            a, b, c, d = rng.randint(12, 97), rng.randint(11, 89), rng.randint(3, 19), rng.randint(25, 250)
            q = f"Compute ({a} * {b}) - ({c} * {d}) accurately and end with '#### <number>'."
            code = f"({a} * {b}) - ({c} * {d})"
            ans_str = str((a * b) - (c * d))
            plan = "Use Python to avoid arithmetic errors in the two products and subtraction."
        elif kind == 1:
            n1, d1 = rng.randint(1, 9), rng.randint(2, 12)
            n2, d2 = rng.randint(1, 9), rng.randint(2, 12)
            q = f"Add the fractions {n1}/{d1} and {n2}/{d2} and give the result as a simplified fraction or integer ending with '#### <number>'."
            code = f"from fractions import Fraction\nstr(Fraction({n1}, {d1}) + Fraction({n2}, {d2}))"
            fval = Fraction(n1, d1) + Fraction(n2, d2)
            ans_str = str(fval.numerator) if fval.denominator == 1 else f"{fval.numerator}/{fval.denominator}"
            plan = "Use Fraction in Python to compute the exact reduced sum."
        elif kind == 2:
            x, y = rng.randint(18, 240), rng.randint(18, 240)
            use_lcm = rng.random() < 0.5
            if use_lcm:
                q = f"What is the least common multiple (LCM) of {x} and {y}? End with '#### <number>'."
                code = f"import math\nmath.lcm({x}, {y})"
                ans_str = str(math.lcm(x, y))
                plan = "Call math.lcm in Python for the exact least common multiple."
            else:
                q = f"What is the greatest common divisor (GCD) of {x} and {y}? End with '#### <number>'."
                code = f"import math\nmath.gcd({x}, {y})"
                ans_str = str(math.gcd(x, y))
                plan = "Call math.gcd in Python for the exact greatest common divisor."
        elif kind == 3:
            n = rng.randint(7, 18)
            k = rng.randint(2, min(7, n - 1))
            q = f"In how many ways can you choose {k} distinct items from {n} items (order does not matter)? End with '#### <number>'."
            code = f"import math\nmath.comb({n}, {k})"
            ans_str = str(math.comb(n, k))
            plan = "Compute the binomial coefficient C(n, k) with math.comb."
        elif kind == 4:
            a = rng.randint(3, 14)
            x_true = rng.randint(-15, 25)
            b = rng.randint(-20, 30)
            rhs = a * x_true + b
            sign = "+" if b >= 0 else "-"
            q = f"Solve for x: {a}x {sign} {abs(b)} = {rhs}. End with '#### <number>'."
            code = f"({rhs} - ({b})) // {a}"
            ans_str = str(x_true)
            plan = "Isolate x by subtracting the constant term and dividing by the coefficient."
        else:
            principal = rng.choice([200, 250, 400, 500, 800, 1000, 1200, 1600])
            rate = rng.choice([5, 10, 20, 25])
            years = rng.randint(2, 3)
            q = f"A balance of ${principal} grows by {rate}% compounded annually for {years} years. What is the final balance? End with '#### <number>'."
            val = Fraction(principal) * (Fraction(100 + rate, 100) ** years)
            ans_str = str(float(val)) if val.denominator != 1 else str(val.numerator)
            code = f"round({principal} * (1 + {rate}/100) ** {years}, 4)"
            plan = "Evaluate compound interest formula P * (1 + r)^t in Python."

        if q in seen_q or PP.is_leaking(q, exact, shingles):
            continue
        res = REPL.run_python_sandboxed(code, timeout_sec=2.0)
        if not res.get("ok"):
            continue
        seen_q.add(q)
        out_block = REPL._format_repl_output(res)
        user = (
            "Think step by step inside <think>...</think>. You may run safe Python inside "
            f"<python>...</python> to verify calculations.\n{q}"
        )
        asst = (
            f"<think>\n{plan}\n<python>\n{code}\n</python>\n{out_block}\n"
            f"The verified result is {ans_str}.\n</think>\n"
            f"The answer is {ans_str}.\n#### {ans_str}"
        )
        out.append(format_block(user, asst))
    return out


def build_abstention_think(
    rng: random.Random,
    exact: Set[str],
    shingles: Set[Tuple[str, ...]],
    target: int = 300,
) -> List[str]:
    places = [
        ("Alderbrook Observatory", "added a 1.2-meter reflector telescope in 2018", "Who funded the telescope dome?", "the funding source"),
        ("Bayview Civic Library", "extended weekday hours until 8:00 PM in April", "How many digital audiobooks does the library own?", "the number of audiobooks"),
        ("Caldera Transit Line", "operates electric shuttles every 15 minutes", "What is the top speed of the shuttles?", "the top speed"),
        ("Dunegrass Botanical Park", "houses 430 documented native plant species", "How many visitors attended last year?", "the annual visitor count"),
        ("Elmhurst Water District", "tested 18 groundwater wells during May", "Which contractor manufactured the pump seals?", "the pump seal manufacturer"),
        ("Frostline Rail Yard", "converted three diesel switchers to battery-electric", "What was the total project budget?", "the total project budget"),
        ("Greenridge Solar Co-op", "installed 620 rooftop panels across four buildings", "Who serves as the co-op treasurer?", "the treasurer's name"),
        ("Harborview Marine Lab", "monitors estuary salinity using six anchored buoys", "What depth is the deepest buoy anchored at?", "the anchor depth"),
        ("Ironwood Timber Mill", "sources certified cedar from regional forestry plots", "How many workers are on the night shift?", "the night shift headcount"),
        ("Juniper Field Station", "logged 318 millimeters of snow during January", "What was the lowest overnight temperature?", "the lowest temperature"),
    ]
    out: List[str] = []
    # Half unanswerable context QA
    while len(out) < target // 2:
        name, fact, question, missing = rng.choice(places)
        tag = f"Report #{rng.randint(100, 9999)}: "
        ctx = f"{tag}{name} {fact}."
        q = f"Context: {ctx}\nQuestion: {question}"
        if PP.is_leaking(q, exact, shingles):
            continue
        user = f"Think step by step inside <think>...</think>, then give a clear final answer.\n{q}"
        asst = (
            f"<think>\nCheck whether the context states {missing}. "
            f"The passage only says that {name} {fact}; {missing} is not mentioned.\n</think>\n"
            f"That information is not in the provided context, so I cannot determine {missing}."
        )
        out.append(format_block(user, asst))
    # Half impossible/underdetermined math
    while len(out) < target:
        mode = len(out) % 4
        if mode == 0:
            c = rng.randint(2, 99)
            q = f"Find a real number x such that x^2 + {c} = 0. End with '#### <number>'."
            reason = f"For every real number x, x^2 >= 0, so x^2 + {c} >= {c} > 0. No real solution exists."
            ans = f"This cannot be solved over the real numbers because x^2 + {c} = 0 has no real solution."
        elif mode == 1:
            k = rng.randint(1, 50)
            q = f"Find an integer n strictly between {k} and {k + 1}. End with '#### <number>'."
            reason = f"{k} and {k + 1} are consecutive integers, so there is no integer strictly between them."
            ans = f"This is impossible because there is no integer strictly between {k} and {k + 1}."
        elif mode == 2:
            v = rng.randint(2, 12)
            q = f"Solve for real angle theta: cos(theta) = {v}. End with '#### <number>'."
            reason = f"For all real theta, -1 <= cos(theta) <= 1, so cos(theta) = {v} has no real solution."
            ans = f"There is no real solution because cosine is bounded between -1 and 1, so cos(theta) cannot equal {v}."
        else:
            tot = rng.randint(15, 95)
            q = f"A box contains red and blue marbles totaling ${tot} in value. How many red marbles are in the box? End with '#### <number>'."
            reason = "The unit prices of red and blue marbles and the count of blue marbles are not provided, so the problem is underdetermined."
            ans = "This cannot be determined because there is insufficient information: the unit prices and blue marble count are missing."
        if PP.is_leaking(q, exact, shingles):
            continue
        user = f"Think step by step inside <think>...</think>, then give a clear final answer.\n{q}"
        asst = f"<think>\n{reason}\nDo not fabricate a numeric final answer.\n</think>\n{ans}"
        out.append(format_block(user, asst))
    return out


def build_non_think_anchors(
    rng: random.Random,
    exact: Set[str],
    shingles: Set[Tuple[str, ...]],
    target: int = 600,
) -> List[str]:
    raw = SFT_V5.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
    rng.shuffle(blocks)
    out: List[str] = []
    for blk in blocks:
        if "<think>" in blk.lower() or len(blk) > 700 or not blk.startswith("User:") or "\nAssistant:" not in blk:
            continue
        u_part = blk.split("\nAssistant:", 1)[0]
        if PP.is_leaking(u_part, exact, shingles):
            continue
        out.append(blk)
        if len(out) >= target:
            break
    return out


def main() -> int:
    t0 = time.time()
    rng = random.Random(20261501)
    exact, shingles = PP.load_all_leak_sets()

    s_gsm = build_gsm8k_think(rng, exact, shingles, target=2000)
    s_math = build_math_think(rng, exact, shingles, target=1200)
    s_py = build_python_think(rng, exact, shingles, target=600)
    s_repl = build_repl_think(rng, exact, shingles, target=300)
    s_abs = build_abstention_think(rng, exact, shingles, target=300)
    s_anc = build_non_think_anchors(rng, exact, shingles, target=600)

    all_blocks = s_gsm + s_math + s_py + s_repl + s_abs + s_anc
    kept_blocks: List[str] = []
    dropped_leaks = 0
    for b in all_blocks:
        u_part = b.split("\nAssistant:", 1)[0]
        if PP.is_leaking(u_part, exact, shingles):
            dropped_leaks += 1
            print(f"[LEAK-DROP] {u_part[:160].replace(chr(10), ' | ')}")
            continue
        kept_blocks.append(b)
    all_blocks = kept_blocks
    rng.shuffle(all_blocks)

    internal_nn = sum(1 for b in all_blocks if "\n\n" in b)
    leaks = sum(1 for b in all_blocks if PP.is_leaking(b.split("\nAssistant:", 1)[0], exact, shingles))
    assert internal_nn == 0, f"Found {internal_nn} blocks with internal double newlines!"
    assert leaks == 0, f"Found {leaks} leaking blocks!"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n\n".join(all_blocks) + "\n", encoding="utf-8", newline="\n")

    manifest: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "output": str(OUT_PATH),
        "bytes": OUT_PATH.stat().st_size,
        "sha256": PP.sha256_file(OUT_PATH),
        "total_blocks": len(all_blocks),
        "internal_double_newlines": internal_nn,
        "eval_val_leaks": leaks,
        "slices": {
            "gsm8k_human_think": len(s_gsm),
            "math_human_think": len(s_math),
            "python_ast_think": len(s_py),
            "repl_live_think": len(s_repl),
            "abstention_think": len(s_abs),
            "non_think_anchors": len(s_anc),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[THINK-SFT] Wrote {len(all_blocks)} blocks ({OUT_PATH.stat().st_size/1024/1024:.2f} MB) -> {OUT_PATH}")
    print(f"[THINK-SFT] Slices: {manifest['slices']} | leaks={leaks} | internal_nn={internal_nn}")
    print(f"[DONE] Saved manifest -> {OUT_MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
