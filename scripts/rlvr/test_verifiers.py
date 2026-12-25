#!/usr/bin/env python3
"""Unit tests for RLVR/GRPO verifiers, AST safety, group advantages, and TSV escaping."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verifiers as V  # noqa: E402


class TestVerifiers(unittest.TestCase):
    def test_tsv_roundtrip(self):
        samples = [
            "plain text",
            "line1\nline2\ttab\\slash\r\nend",
            "def f(x):\n\treturn x + 1\n",
        ]
        for s in samples:
            self.assertEqual(V.unescape_tsv(V.escape_tsv(s)), s.replace("\r", "\r"))

    def test_gsm8k_extraction(self):
        r, ext, ok = V.verify_gsm8k("Compute 6*7 = 42.\n#### 42", "42")
        self.assertTrue(ok)
        self.assertEqual(r, 1.0)
        self.assertEqual(ext, "42")

        r, ext, ok = V.verify_gsm8k("Total is \\boxed{$1,250.50}.", "1250.5")
        self.assertTrue(ok)
        self.assertEqual(r, 1.0)

        r, ext, ok = V.verify_gsm8k("So the answer is 18.", "18")
        self.assertTrue(ok)
        self.assertEqual(r, 1.0)

        r, ext, ok = V.verify_gsm8k("Result is 3/4", "0.75")
        self.assertTrue(ok)
        self.assertEqual(r, 1.0)

        r, ext, ok = V.verify_gsm8k("Maybe 99 or 100.", "42")
        self.assertFalse(ok)
        self.assertEqual(r, 0.0)
        self.assertEqual(ext, "100")

        r, _, ok = V.verify_gsm8k("#### 12", "12", format_bonus=0.1)
        self.assertTrue(ok)
        self.assertAlmostEqual(r, 1.1)

    def test_mbpp_pass_fail_syntax_timeout_unsafe(self):
        code_ok = "```python\ndef add(a, b):\n    return a + b\n```"
        r, ok, reason = V.verify_python_mbpp(
            code_ok, [], ["assert add(1, 2) == 3", "assert add(-1, 5) == 4"]
        )
        self.assertTrue(ok)
        self.assertEqual(r, 1.0)
        self.assertEqual(reason, "pass")

        code_bad = "def add(a, b):\n    return a - b"
        r, ok, _ = V.verify_python_mbpp(
            code_bad, [], ["assert add(2, 2) == 4", "assert add(1, 2) == 3"], partial_credit=True
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(r, 0.0)

        code_syn = "def add(a, b:\n    return a"
        r, ok, reason = V.verify_python_mbpp(code_syn, [], ["assert add(1, 1) == 2"])
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("syntax_error"))

        code_unsafe = "import os\ndef f():\n    return os.listdir('.')"
        r, ok, reason = V.verify_python_mbpp(code_unsafe, [], ["assert f() is not None"])
        self.assertFalse(ok)
        self.assertEqual(reason, "forbidden_import: os")

        code_open = "def f():\n    return open('x').read()"
        r, ok, reason = V.verify_python_mbpp(code_open, [], ["assert f() == ''"])
        self.assertFalse(ok)
        self.assertEqual(reason, "forbidden_call: open")

        code_loop = "def f():\n    while True:\n        pass"
        r, ok, reason = V.verify_python_mbpp(code_loop, [], ["assert f() == 0"], timeout_sec=0.5)
        self.assertFalse(ok)
        self.assertEqual(reason, "timeout")

    def test_group_advantages(self):
        advs, hv = V.compute_group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertFalse(hv)
        self.assertEqual(advs, [0.0, 0.0, 0.0, 0.0])

        advs, hv = V.compute_group_advantages([0.0, 1.0, 0.0, 1.0])
        self.assertTrue(hv)
        self.assertAlmostEqual(sum(advs), 0.0, places=5)
        self.assertAlmostEqual(advs[0], -1.0, places=4)
        self.assertAlmostEqual(advs[1], 1.0, places=4)

    def test_dapo_zero_variance_topup(self):
        import run_rlvr_grpo as R

        batch = [("gsm8k", {"id": f"g{i}", "question": "1+1?", "gold_number": "2"}) for i in range(6)]
        mock = R.generate_mock_rollouts(batch, g=4, zero_var_frac=0.5, wave_idx=0)
        kept = 0
        for _, item in batch:
            rews = [V.verify_gsm8k(c, item["gold_number"])[0] for c in mock[item["id"]]]
            _, hv = V.compute_group_advantages(rews)
            if hv:
                kept += 1
        self.assertEqual(kept, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
