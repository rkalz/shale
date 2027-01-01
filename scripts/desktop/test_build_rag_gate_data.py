#!/usr/bin/env python3
"""Unit tests for dynamic zero-leak LeakGuard and gate data helpers."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import build_rag_gate_data as G  # noqa: E402


class TestLeakGuard(unittest.TestCase):
    def _make_guard(self, td: str) -> G.LeakGuard:
        eval_dir = Path(td) / "evals"
        scripts_dir = Path(td) / "scripts_eval"
        eval_dir.mkdir(parents=True)
        scripts_dir.mkdir(parents=True)
        rows = [
            {"query": "When did Zenith Prime 4 release for handheld consoles?"},
            {"question": "What happened during the Zephyr 9 mission in 2041?"},
            {"turns": ["Tell me about Cobalt Harbor.", "Who built the lighthouse there?"]},
        ]
        (eval_dir / "sample.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        # Results dir must be ignored
        res_dir = eval_dir / "results"
        res_dir.mkdir()
        (res_dir / "old.jsonl").write_text(json.dumps({"query": "Unblocked result row only"}) + "\n", encoding="utf-8")
        (scripts_dir / "probe.py").write_text('PROMPTS = ["What does the phrase silver lining mean?"]\n', encoding="utf-8")
        (scripts_dir / "test_ignore.py").write_text('PROMPTS = ["Ignored unit test phrase fixture"]\n', encoding="utf-8")
        return G.LeakGuard(eval_dir, scripts_dir)

    def test_exact_and_case_punct_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = self._make_guard(td)
            self.assertTrue(g.is_blocked("when did zenith prime 4 release for handheld consoles"))
            self.assertTrue(g.is_blocked("What does the phrase silver lining mean"))
            self.assertFalse(g.is_blocked("Unblocked result row only"))
            self.assertFalse(g.is_blocked("Ignored unit test phrase fixture"))

    def test_five_gram_shingle_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = self._make_guard(td)
            self.assertTrue(g.is_blocked("Hey please tell me when did zenith prime 4 release today?"))

    def test_dynamic_entity_ngrams_without_hardcoding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = self._make_guard(td)
            # Dynamically extracted from temp eval fixtures
            self.assertTrue(g.is_blocked_entity("Zenith Prime 4"))
            self.assertTrue(g.is_blocked_entity("Zephyr 9"))
            self.assertTrue(g.is_blocked_entity("Cobalt Harbor"))
            # Entities not present in the temp fixtures must NOT be hardcoded-blocked
            self.assertFalse(g.is_blocked_entity("Apollo 8"))
            self.assertFalse(g.is_blocked_entity("Halo 3"))
            self.assertFalse(g.is_blocked_entity("Quantum Mechanics"))

    def test_inverted_index_jaccard_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            g = self._make_guard(td)
            # Shares 7/9 tokens (0.778 >= 0.70) with "what happened during the zephyr 9 mission in 2041"
            self.assertTrue(g.is_blocked("what happened during the zephyr 9 mission in 2042"))
            # Distinct topic passes cleanly
            self.assertFalse(g.is_blocked("how do volcanoes form along tectonic plate boundaries"))

    def test_clean_and_surface_augmentation(self) -> None:
        self.assertEqual(G.clean_one_line("User:  hello\tworld  Assistant: "), "hello world")
        rng = random.Random(123)
        outs = {G.augment_surface_style("who built the telescope", rng) for _ in range(40)}
        self.assertTrue(any(o == "who built the telescope" for o in outs))
        self.assertTrue(any(o == "Who built the telescope?" for o in outs))
        # Declarative sentence gets period
        rng2 = random.Random(0)
        puncts = {G.augment_surface_style("tell me about Mars", rng2)[-1] for _ in range(40)}
        self.assertIn(".", puncts)


if __name__ == "__main__":
    unittest.main()
