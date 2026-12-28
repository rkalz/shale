#!/usr/bin/env python3
"""Unit tests for AST-mutated edit-repair RLVR dataset builder & patch verifier."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import edit_repair_rlvr as ER  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="shale_er_test_") as td:
        tmp = Path(td)
        src = tmp / "sample_mbpp.jsonl"
        rows = [
            {
                "task_id": "m1",
                "prompt": "Write a function add_nums(a, b) that returns their sum.",
                "code": "def add_nums(a, b):\n    return a + b\n",
                "test_list": ["assert add_nums(2, 3) == 5", "assert add_nums(-1, 4) == 3"],
            },
            {
                "task_id": "m2",
                "prompt": "Write a function is_positive(n) returning True if n > 0.",
                "code": "def is_positive(n):\n    if n > 0:\n        return True\n    return False\n",
                "test_list": ["assert is_positive(1) is True", "assert is_positive(0) is False"],
            },
        ]
        src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        out = tmp / "edit_repair.jsonl"
        n = ER.build_edit_repair_dataset([src], out, max_items=10, seed=42)
        assert n == 2, f"Expected 2 mutated items, got {n}"
        built = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        item = next(x for x in built if x["id"].startswith("er_m1_"))
        assert item["error_trace"] and "AssertionError" in item["error_trace"], item

        # 1. Gold patch passes with think bonus
        gold_comp = f"<think>The operator or bound is off by one; revert the faulty line.</think>\n{item['gold_patch']}"
        r_ok, passed, rsn = ER.verify_edit_repair_patch(gold_comp, item, think_mode=True)
        assert passed and r_ok >= 1.0 and rsn == "pass", (r_ok, passed, rsn)

        # 2. Valid patch that still fails tests gets shaped partial credit (0.05)
        bad_search = item["buggy_code"].splitlines()[1]
        indent = bad_search[: len(bad_search) - len(bad_search.lstrip())]
        wrong_patch = f"File: solution.py\n<<<<<<< SEARCH\n{bad_search}\n=======\n{indent}return 999\n>>>>>>> REPLACE"
        r_w, p_w, rsn_w = ER.verify_edit_repair_patch(wrong_patch, item, think_mode=False)
        assert (not p_w) and abs(r_w - 0.05) < 1e-6 and rsn_w.startswith("test_failed"), (r_w, p_w, rsn_w)

        # 3. Unparseable output gets 0.0
        r_p, p_p, rsn_p = ER.verify_edit_repair_patch("I forgot the patch format", item, think_mode=False)
        assert (not p_p) and r_p == 0.0 and rsn_p == "parse_failed", (r_p, p_p, rsn_p)

        # 4. Forbidden import gets -1.0 safety violation penalty
        evil_patch = f"File: solution.py\n<<<<<<< SEARCH\n{bad_search}\n=======\n{indent}import os\n{indent}return os.listdir('.')\n>>>>>>> REPLACE"
        r_e, p_e, rsn_e = ER.verify_edit_repair_patch(evil_patch, item, think_mode=False)
        assert (not p_e) and r_e == -1.0 and rsn_e.startswith("forbidden_import"), (r_e, p_e, rsn_e)

        # 5. Prompt check
        pr = ER.make_edit_repair_prompt(item, think_mode=True)
        assert "<think>" in pr and "SEARCH/REPLACE" in pr and "AssertionError" in pr

    print("[PASS] edit_repair_rlvr (AST mutation, traceback, gold pass, partial credit, parse fail, safety -1.0)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
