#!/usr/bin/env python3
"""Unit tests for scripts/tools/shale_python_repl.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shale_python_repl as R  # noqa: E402


class TestShalePythonRepl(unittest.TestCase):
    def test_arithmetic_auto_print(self) -> None:
        res = R.run_python_sandboxed("17 * 23 + 9")
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["stdout"], "400")

    def test_fractions_and_math(self) -> None:
        code = "from fractions import Fraction\nimport math\nFraction(1, 3) + Fraction(1, 6)"
        res = R.run_python_sandboxed(code)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["stdout"], "Fraction(1, 2)")

    def test_multiline_function(self) -> None:
        code = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\nfib(10)"
        res = R.run_python_sandboxed(code)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["stdout"], "55")

    def test_blocked_import(self) -> None:
        res = R.run_python_sandboxed("import os\nos.listdir('.')")
        self.assertFalse(res["ok"])
        self.assertIn("forbidden_import", str(res["error"]))

    def test_blocked_call(self) -> None:
        res = R.run_python_sandboxed("open('/etc/passwd').read()")
        self.assertFalse(res["ok"])
        self.assertIn("forbidden_call", str(res["error"]))

    def test_blocked_dunder_escape(self) -> None:
        res = R.run_python_sandboxed("().__class__.__bases__[0].__subclasses__()")
        self.assertFalse(res["ok"])
        self.assertIn("forbidden_attr", str(res["error"]))

    def test_blocked_builtins_name(self) -> None:
        res = R.run_python_sandboxed("__builtins__")
        self.assertFalse(res["ok"])
        self.assertIn("forbidden_name", str(res["error"]))

    def test_syntax_error(self) -> None:
        res = R.run_python_sandboxed("def broken(:\n  pass")
        self.assertFalse(res["ok"])
        self.assertIn("syntax_error", str(res["error"]))

    def test_timeout(self) -> None:
        res = R.run_python_sandboxed("while True:\n    pass", timeout_sec=0.5)
        self.assertFalse(res["ok"])
        self.assertIn("timeout", str(res["error"]))

    def test_output_truncation(self) -> None:
        res = R.run_python_sandboxed("print('A' * 10000)", max_output_chars=256)
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["truncated"])
        self.assertIn("[truncated]", str(res["stdout"]))

    def test_multiturn_mock_loop(self) -> None:
        out = R.solve_with_python_loop(
            prompt="Compute 19 * 21 using <python>...</python>.\n",
            max_turns=3,
            mock_responses=[
                "Let me compute that:\n<python>\n19 * 21\n</python>",
                "The product is 399.\n#### 399",
            ],
        )
        self.assertEqual(out["n_tool_calls"], 1)
        self.assertIn("<output>\n399\n</output>", str(out["final_transcript"]))
        self.assertIn("#### 399", str(out["final_transcript"]))

    def test_multiturn_think_python_loop(self) -> None:
        out = R.solve_with_python_loop(
            prompt="Compute 19 * 21.\n",
            max_turns=3,
            think_mode=True,
            mock_responses=[
                "<think>\nLet me verify 19 * 21 with Python:\n<python>\n19 * 21\n</python>",
                "So 19 * 21 = 399.\n</think>\nThe product is 399.\n#### 399",
            ],
        )
        self.assertEqual(out["n_tool_calls"], 1)
        self.assertTrue(out["has_think"])
        self.assertIn("<output>\n399\n</output>", str(out["think_text"]))
        self.assertTrue(str(out["final_answer"]).endswith("#### 399"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
