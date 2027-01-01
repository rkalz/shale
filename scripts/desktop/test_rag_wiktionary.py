#!/usr/bin/env python3
"""Unit tests for rag_wiktionary.py (pure CPU, no network required)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib import rag_wiktionary as RW  # noqa: E402


class TestRagWiktionary(unittest.TestCase):
    def test_idiom_prioritized_as_tier0(self) -> None:
        entry = {
            "lang_code": "en",
            "word": "break a leg",
            "pos": "phrase",
            "senses": [
                {"tags": ["idiomatic", "theater"], "glosses": ["Good luck, especially before a performance."]},
            ],
        }
        res = RW.classify_and_format_entry(entry)
        self.assertIsNotNone(res)
        tier, key, txt = res  # type: ignore[misc]
        self.assertEqual(tier, 0)
        self.assertEqual(key, "break a leg|phrase")
        self.assertTrue(txt.startswith("[Wiktionary | break a leg]"))
        self.assertIn("Good luck", txt)

    def test_single_word_concise_is_tier2_and_skips_form_of(self) -> None:
        form_of = {
            "lang_code": "en",
            "word": "running",
            "pos": "verb",
            "senses": [{"form_of": [{"word": "run"}], "glosses": ["present participle of run"]}],
        }
        self.assertIsNone(RW.classify_and_format_entry(form_of))

        plural_stub = {
            "lang_code": "en",
            "word": "cats",
            "pos": "noun",
            "senses": [{"glosses": ["plural of cat"]}],
        }
        self.assertIsNone(RW.classify_and_format_entry(plural_stub))

        good = {
            "lang_code": "en",
            "word": "serendipity",
            "pos": "noun",
            "etymology_text": "Coined by Horace Walpole in 1754.",
            "senses": [{"glosses": ["An unsought, unintended, or unexpected discovery that is fortunate."]}],
        }
        res = RW.classify_and_format_entry(good)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], 2)  # type: ignore[index]

    def test_skips_non_english_and_obsolete(self) -> None:
        fr = {"lang_code": "fr", "word": "bonjour", "pos": "intj", "senses": [{"glosses": ["hello"]}]}
        self.assertIsNone(RW.classify_and_format_entry(fr))
        obs = {
            "lang_code": "en",
            "word": "forswunk",
            "pos": "adj",
            "etymology_text": "Old English.",
            "senses": [{"tags": ["obsolete"], "glosses": ["Completely exhausted by labor."]}],
        }
        self.assertIsNone(RW.classify_and_format_entry(obs))


if __name__ == "__main__":
    unittest.main()
