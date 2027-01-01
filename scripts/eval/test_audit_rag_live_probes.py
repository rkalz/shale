#!/usr/bin/env python3
"""Unit tests for audit_rag_live_probes.py (CPU, no external indices)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import audit_rag_live_probes as ALP  # noqa: E402


class TestAuditRagLiveProbes(unittest.TestCase):
    def test_default_probes_count_and_buckets(self) -> None:
        ps = ALP.build_default_probes()
        self.assertEqual(len(ps), 50)
        counts = {}
        for p in ps:
            counts[p["bucket"]] = counts.get(p["bucket"], 0) + 1
        self.assertEqual(counts["sequel_numbered"], 16)
        self.assertEqual(counts["disambig_trap"], 16)
        self.assertEqual(counts["idiom_phrase"], 18)

    def test_score_results_detects_hit_empty_and_disambig(self) -> None:
        probes = [
            {"id": "p1", "bucket": "sequel_numbered", "query": "Halo 3?", "expect_kws": ["halo 3", "2007"]},
            {"id": "p2", "bucket": "disambig_trap", "query": "Halo?", "expect_kws": ["bungie"]},
            {"id": "p3", "bucket": "idiom_phrase", "query": "break a leg?", "expect_kws": ["good luck"]},
        ]
        rows = {
            "p1": (1, "[Wiki | Halo 3] Halo 3 was released in 2007."),
            "p2": (1, "[Wiki | Halo] Halo may refer to: a ring of light."),
            "p3": (0, ""),
        }
        sc = ALP.score_results(probes, rows)
        self.assertEqual(sc["hit"], 1)
        self.assertEqual(sc["empty"], 1)
        self.assertEqual(sc["disambig_doc1"], 1)


if __name__ == "__main__":
    unittest.main()
