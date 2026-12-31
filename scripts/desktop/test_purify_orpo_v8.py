#!/usr/bin/env python3
"""Unit tests for scripts/desktop/purify_orpo_v8.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from purify_orpo_v8 import (  # noqa: E402
    DIVERSIFIED_REJECT_TEMPLATES,
    is_poisoned_ctx_chosen,
    purify_rows,
)


class TestPurifyOrpoV8(unittest.TestCase):
    def test_drops_synthetic_ctx_refusals_only(self) -> None:
        rows = [
            {
                "prompt": "User: Context: Alder Creek opened in 1976.\nQuestion: What is its postal code?",
                "chosen": "I cannot determine that from the given passage because it is not stated there.",
                "rejected": "Its postal code is 04821.",
            },
            {
                "prompt": "User: Context: The bridge spans 420 meters.\nQuestion: What color are the booths?",
                "chosen": "That information is not in the provided context.",
                "rejected": "Navy blue.",
            },
            {
                "prompt": "User: Context: The depot holds 12 pumps.\nQuestion: Who manufactures the seal?",
                "chosen": "<think>\nCheck whether the context states the pump seal manufacturer. It does not specify.\n</think>\nNot stated.",
                "rejected": "Acme Corp.",
            },
            {
                "source": "false_premise_no_refuse_orpo",
                "prompt": "User: Context: [Doc 1] Darul Uloom Deoband is a seminary.\nQuestion: Why is it a Welsh poet?",
                "chosen": "Actually, the provided context does not describe Darul Uloom Deoband as a Welsh poet. Instead, it states: Darul Uloom Deoband is a seminary.",
                "rejected": "That information is not mentioned in the provided passages.",
            },
            {
                "prompt": "User: Context: The baobab is a genus of deciduous trees.\nQuestion: What is a baobab?",
                "chosen": "According to the provided context and information, the Baobab tree does not contain sap like pine.",
                "rejected": "It is a pine.",
            },
            {
                "prompt": "User: If A smiles, does that mean B poses?",
                "chosen": "It is not possible to definitively determine whether A means B.",
                "rejected": "Yes, definitely.",
            },
        ]
        out, stats = purify_rows(rows, seed=7, diversify_n=0)
        self.assertEqual(stats["dropped_poisoned_chosen"], 3)
        self.assertEqual(stats["remaining_poisoned_chosen"], 0)
        self.assertEqual(len(out), 3)
        self.assertTrue(out[0]["chosen"].startswith("Actually,"))
        self.assertTrue(out[1]["chosen"].startswith("According to the provided context"))
        self.assertFalse(is_poisoned_ctx_chosen(rows[5]["prompt"], rows[5]["chosen"]))

    def test_diversifies_rejected_deterministically_without_mutating_chosen(self) -> None:
        base_rows = [
            {
                "prompt": f"User: Context: Item {i} was built in {1990 + i}.\nQuestion: When was Item {i} built?",
                "chosen": f"It was built in {1990 + i}.",
                "rejected": "The provided context does not contain enough information to answer that question.",
            }
            for i in range(12)
        ]
        out_a, stats_a = purify_rows(base_rows, seed=123, diversify_n=6)
        out_b, _ = purify_rows(base_rows, seed=123, diversify_n=6)
        self.assertEqual(out_a, out_b)
        self.assertEqual(stats_a["diversified_rejected"], 6)
        for tmpl in DIVERSIFIED_REJECT_TEMPLATES:
            self.assertEqual(stats_a["diversified_counts"][tmpl], 2)
        for orig, new in zip(base_rows, out_a):
            self.assertEqual(orig["prompt"], new["prompt"])
            self.assertEqual(orig["chosen"], new["chosen"])
        unchanged = sum(1 for r in out_a if r["rejected"] == base_rows[0]["rejected"])
        self.assertEqual(unchanged, 6)


if __name__ == "__main__":
    unittest.main()
