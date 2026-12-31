#!/usr/bin/env python3
"""Unit tests for scripts/desktop/prepare_next_sft_v11.py."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from prepare_next_sft_v11 import (  # noqa: E402
    build_aqua_think_slice,
    build_gsm8k_think_slice,
    build_sciq_slices,
    build_squad_distractor_slices,
    is_well_formed_think,
    strip_gsm8k_answer,
)
from purify_orpo_v8 import is_poisoned_ctx_chosen  # noqa: E402


class TestPrepareNextSftV11(unittest.TestCase):
    def test_strip_gsm8k_answer(self) -> None:
        raw = "She bought 3*4 = <<3*4=12>>12 apples.\nThen gave 2 away: 12-2 = <<12-2=10>>10.\n#### 10"
        cleaned = strip_gsm8k_answer(raw)
        self.assertNotIn("<<", cleaned)
        self.assertNotIn("####", cleaned)
        self.assertIn("12 apples.", cleaned)
        self.assertIn("10.", cleaned)

    def test_sciq_disjoint_slices(self) -> None:
        rows = [
            {
                "question": f"What scientific term describes concept number {i} in biology?",
                "correct_answer": f"concept_{i}",
                "distractor1": "alpha",
                "distractor2": "beta",
                "distractor3": "gamma",
                "support": "This detailed textbook explanation defines the biological mechanism clearly across temperatures.",
            }
            for i in range(6)
        ]
        sft, think = build_sciq_slices(rows, random.Random(42), n_sft=3, n_think=3)
        self.assertEqual(len(sft), 3)
        self.assertEqual(len(think), 3)
        self.assertTrue(any("Options:" in r["prompt"] for r in sft))
        for r in think:
            self.assertTrue(is_well_formed_think(r["response"]))
        sft_resps = {r["response"].split(") ", 1)[-1] for r in sft}
        think_resps = {r["response"].split("</think>\n", 1)[1] for r in think}
        self.assertTrue(sft_resps.isdisjoint(think_resps))

    def test_squad_distractor_and_anti_echo_orpo(self) -> None:
        rows = [
            {
                "title": f"Topic_{i}",
                "context": f"Topic {i} was founded in city_{i} during 19{80 + i}.",
                "question": f"Where was Topic {i} founded?",
                "answers": {"text": [f"city_{i}"]},
            }
            for i in range(6)
        ]
        # Add title-echo answer that must be filtered out
        rows.append(
            {
                "title": "Echo_Title",
                "context": "Echo Title is an example.",
                "question": "What is this?",
                "answers": {"text": ["Echo Title"]},
            }
        )
        sft, orpo = build_squad_distractor_slices(rows, random.Random(7), n_sft=3, n_orpo=2)
        self.assertEqual(len(sft), 3)
        self.assertEqual(len(orpo), 2)
        self.assertIn("[Doc 3 |", sft[0]["prompt"])
        self.assertTrue(any("According to the provided context," in r["rejected"] for r in orpo))
        self.assertTrue(any("Based on the context, the answer is" in r["rejected"] for r in orpo))
        for r in orpo:
            self.assertFalse(is_poisoned_ctx_chosen(r["prompt"], r["chosen"]))

    def test_gsm8k_and_aqua_think_and_leak_filter(self) -> None:
        gsm = [
            {
                "question": "Alice has 4 boxes with 5 books each. How many books total?",
                "answer_text": "Total books = 4*5 = <<4*5=20>>20 books.\n#### 20",
                "gold_number": "20",
            },
            {
                "question": "SECRET_LEAK question with many words here to pass length.",
                "answer_text": "Step one is to compute 1+1 = <<1+1=2>>2 clearly.\n#### 2",
                "gold_number": "2",
            },
        ]
        out_g = build_gsm8k_think_slice(gsm, random.Random(1), target=5, is_leaking=lambda s: "SECRET_LEAK" in s)
        self.assertEqual(len(out_g), 1)
        self.assertTrue(is_well_formed_think(out_g[0]["response"]))
        self.assertNotIn("<<", out_g[0]["response"])

        aqua = [
            {
                "question": "If x + 3 = 10, what is the value of 2x?",
                "options": ["A)10", "B)12", "C)14", "D)16", "E)18"],
                "rationale": "Subtract 3 from both sides to get x = 7. Multiply by 2 to get 2x = 14.",
                "correct": "C",
            }
        ]
        out_a = build_aqua_think_slice(aqua, random.Random(1), target=5)
        self.assertEqual(len(out_a), 1)
        self.assertTrue(is_well_formed_think(out_a[0]["response"]))
        self.assertTrue(out_a[0]["response"].endswith("C) 14"))


if __name__ == "__main__":
    unittest.main()
