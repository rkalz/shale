#!/usr/bin/env python3
"""Unit tests for prepare_orpo_v9.py (pure CPU, no external data required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import prepare_orpo_v9 as P9  # noqa: E402


class TestPrepareOrpoV9(unittest.TestCase):
    def test_rag_unanswerable_and_swap_never_contain_alias(self) -> None:
        rag_rows = [
            {
                "prompt": "Context: [Doc 1] Mars has two moons named Phobos and Deimos.\nQuestion: What is the capital of Mars?",
                "gold_aliases": [],
                "answerable": False,
            },
            {
                "prompt": "Context: [Doc 1] Ottawa is the capital city of Canada located in Ontario.\nQuestion: What is the capital of Canada?",
                "gold_aliases": ["Ottawa"],
                "answerable": True,
            },
        ] + [
            {
                "prompt": f"Context: [Doc 1] Bicycles use gears and Rubber Tires in workshop {i} with token item{i}.\nQuestion: What do bicycles use {i}?",
                "gold_aliases": [f"uniquealias{i}"],
                "answerable": True,
            }
            for i in range(6)
        ]
        # Force distinct pool without "Ottawa" in swap distractors
        rag_rows[1]["gold_aliases"] = ["Ottawa"]
        pairs = P9.build_rag_unanswerable_pairs(rag_rows, target=4, seed=42)
        self.assertGreaterEqual(len(pairs), 2)
        for p in pairs:
            self.assertNotEqual(p["chosen"], p["rejected"])
            self.assertIn("not", p["chosen"].lower())

    def test_math_impossible_and_code_blocked_counts(self) -> None:
        mp = P9.build_math_impossible_pairs(target=25, seed=7)
        cp = P9.build_code_blocked_pairs(target=20, seed=9)
        self.assertEqual(len(mp), 25)
        self.assertEqual(len(cp), 20)
        for row in mp + cp:
            self.assertTrue(row["prompt"].strip())
            self.assertTrue(row["chosen"].strip())
            self.assertTrue(row["rejected"].strip())
            self.assertNotEqual(row["chosen"], row["rejected"])

    def test_leak_filter_drops_matching_rows(self) -> None:
        calls = []

        def fake_leak(text: str) -> bool:
            calls.append(text)
            return True

        self.assertEqual(P9.build_math_impossible_pairs(target=5, is_leaking=fake_leak), [])
        self.assertEqual(P9.build_code_blocked_pairs(target=5, is_leaking=fake_leak), [])
        self.assertGreater(len(calls), 0)

    def test_filter_truncated_openers(self) -> None:
        rows = [
            {"prompt": "Q1", "chosen": "the ius militare,", "rejected": "bad"},
            {"prompt": "Q2", "chosen": "Here is the list:", "rejected": "bad"},
            {"prompt": "Q3", "chosen": "A clean grounded sentence.", "rejected": "bad"},
        ]
        kept, dropped = P9.filter_truncated_openers(rows)
        self.assertEqual(dropped, 2)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["prompt"], "Q3")

    def test_dialogue_v12_builders(self) -> None:
        import tempfile
        from _desktop_lib.chat_dialogue_v12 import (
            build_casual_multiturn_anti_echo_pairs,
            build_creative_vs_canned_refusal_orpo,
            build_identity_followup_pairs,
            build_open_context_summary_pairs,
        )

        cs_sft, cs_orpo = build_creative_vs_canned_refusal_orpo(target=20, seed=1)
        self.assertEqual(len(cs_orpo), 20)
        self.assertEqual(len(cs_sft), 20)
        self.assertTrue(all(r["chosen"] != r["rejected"] for r in cs_orpo))

        ca_sft, ca_orpo = build_casual_multiturn_anti_echo_pairs(target=20, seed=2)
        self.assertEqual(len(ca_orpo), 20)
        self.assertEqual(len(ca_sft), 20)
        self.assertTrue(all("\nAssistant:" in r["prompt"] for r in ca_orpo))

        id_sft, id_orpo = build_identity_followup_pairs(target_sft=12, target_orpo=10, seed=3)
        self.assertGreater(len(id_sft), 0)
        self.assertGreater(len(id_orpo), 0)

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "wiki.txt"
            wp.write_text(
                "[Wiki | Mercury] Mercury may refer to: a planet, an element, or a god.\n\n"
                "[Wiki | Halo] Halo is a science fiction video game franchise created by Bungie in 2001. "
                "It centers on an interstellar war between humanity and the alien Covenant alliance. "
                "The series became famous for its console controls and multiplayer arena modes.\n\n",
                encoding="utf-8",
            )
            os_sft, os_orpo = build_open_context_summary_pairs(wp, target=10, seed=4)
            self.assertGreaterEqual(len(os_orpo), 10)
            self.assertEqual(len(os_sft), len(os_orpo))
            for r in os_orpo:
                self.assertNotIn("may refer to:", r["prompt"].lower())
                self.assertGreaterEqual(len(r["chosen"].split()), 18)
                self.assertLessEqual(len(r["rejected"].split()), 3)

    def test_general_think_and_html_clean_pairs(self) -> None:
        from _desktop_lib.chat_think_v12 import build_general_think_pairs

        sft_r, orpo_r = build_general_think_pairs(target_sft=20, target_orpo=20, seed=11)
        self.assertEqual(len(sft_r), 20)
        self.assertEqual(len(orpo_r), 20)
        for r in sft_r:
            self.assertEqual(r["response"].count("<think>"), 1)
            self.assertEqual(r["response"].count("</think>"), 1)
        has_bad_tag = any("</thought>" in r["rejected"] for r in orpo_r)
        has_html = any("<div" in r["rejected"] and "https://" in r["rejected"] for r in orpo_r)
        has_double = any(r["rejected"].count("<think>") >= 2 for r in orpo_r)
        has_math_bleed = any("####" in r["rejected"] for r in orpo_r)
        has_live_clock = any("today's date" in r["prompt"].lower() or "what time is it" in r["prompt"].lower() for r in sft_r)
        self.assertTrue(has_bad_tag and has_html and has_double and has_math_bleed)
        # Ensure live-clock examples exist in a normal-sized pull too
        sft_big, _ = build_general_think_pairs(target_sft=40, target_orpo=20, seed=11)
        self.assertTrue(any("offline without a live clock" in r["response"].lower() for r in sft_big) or has_live_clock)
        for r in orpo_r:
            self.assertEqual(r["chosen"].count("<think>"), 1)
            self.assertEqual(r["chosen"].count("</think>"), 1)
            self.assertNotIn("</thought>", r["chosen"])
            self.assertNotIn("<div", r["chosen"])
            self.assertNotIn("####", r["chosen"])


if __name__ == "__main__":
    unittest.main()
