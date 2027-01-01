#!/usr/bin/env python3
"""Unit tests for audit_rlvr_pools.py (CPU, temp files only)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import audit_rlvr_pools as ARP  # noqa: E402


class TestAuditRlvrPools(unittest.TestCase):
    def test_audit_detects_bad_syntax_dup_and_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "python_test_rlvr.jsonl"
            rows = [
                {"prompt": "Write a function to add two numbers safely.", "reference_code": "def add(a, b):\n    return a + b\n", "test_list": ["assert add(1,2)==3"]},
                {"prompt": "Write a function to add two numbers safely.", "reference_code": "def bad(:\n", "test_list": ["assert True"]},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            exact = {" ".join(ARP._norm_words(rows[0]["prompt"]))}
            st = ARP.audit_pool_file(p, exact, set())
            self.assertEqual(st["rows"], 2)
            self.assertEqual(st["dup_prompts"], 1)
            self.assertEqual(st["py_syntax_bad"], 1)
            self.assertEqual(st["eval_leaks"], 2)

    def test_scrub_pool_leaks_keeps_clean_rows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "math_test.jsonl"
            rows = [
                {"question": "What is the unique leak problem in test set alpha?", "gold_number": "7"},
                {"question": "What is the completely clean training problem beta?", "gold_number": "12"},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            exact = {" ".join(ARP._norm_words(rows[0]["question"]))}
            dropped = ARP.scrub_pool_leaks(p, exact, set())
            self.assertEqual(dropped, 1)
            st = ARP.audit_pool_file(p, exact, set())
            self.assertEqual(st["rows"], 1)
            self.assertEqual(st["eval_leaks"], 0)
            self.assertEqual(st["missing_ans"], 0)


if __name__ == "__main__":
    unittest.main()
