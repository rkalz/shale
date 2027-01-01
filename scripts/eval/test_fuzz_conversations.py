#!/usr/bin/env python3
"""Unit tests for upgraded fuzz_conversations.py detectors & 6 organic chat tracks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import fuzz_conversations as FC  # noqa: E402
from _eval_lib.fuzz_organic_tracks import build_organic_conversations  # noqa: E402


class TestFuzzConversations(unittest.TestCase):
    def test_repeat_any_and_partial_repeat(self) -> None:
        prev = [
            "I don't have access to future outcomes or live records right now.",
            "Blue is a calm and versatile color for most designs.",
        ]
        bugs_exact = FC.detect_bugs(
            "I don't have access to future outcomes or live records right now.",
            "Pick a color", prev, 2, {},
        )
        self.assertIn("repeat_any_prev_turn", bugs_exact)
        self.assertNotIn("repeat_prev_turn", bugs_exact)

        bugs_partial = FC.detect_bugs(
            "Sorry, I don't have access to future outcomes or live records right now either.",
            "Try again", prev, 2, {},
        )
        self.assertIn("partial_repeat_prev_turn", bugs_partial)

    def test_user_echo_over_refusal_and_open_short_span(self) -> None:
        self.assertIn("user_echo", FC.detect_bugs("That's a strong feeling.", "That's a strong feeling.", [], 0, {}))
        self.assertIn(
            "over_refusal",
            FC.detect_bugs("I don't have access to live records, so I can't answer that.", "Pick a random color", [], 0, {"no_refuse": True}),
        )
        self.assertIn("short_span_on_open", FC.detect_bugs("Halo", "Tell me about the Halo video games", [], 0, {}))

    def test_rag_disambig_spurious_and_identity(self) -> None:
        bugs = FC.detect_bugs(
            "I am a student and like BERT, trained on text.",
            "what do you mean", [], 0,
            {"expect_no_rag": True, "check_identity_drift": True},
            rag_ctx="[Wiki | Mercury] Mercury may refer to: a planet or element.",
        )
        self.assertIn("rag_disambig_hijack", bugs)
        self.assertIn("spurious_rag_inject", bugs)
        self.assertIn("persona_drift", bugs)
        self.assertIn("identity_drift", bugs)

    def test_html_bad_think_url_and_prompt_template_bleed(self) -> None:
        bugs = FC.detect_bugs(
            '<think>hmm</thought>\n<div class="x">Check https://fake.example/a</div>\nWrite a Python snippet for the following task:',
            "Give me a quick study tip.", [], 0, {},
        )
        self.assertIn("malformed_think_tag", bugs)
        self.assertIn("html_tag_bleed", bugs)
        self.assertIn("unrequested_url", bugs)
        self.assertIn("prompt_template_bleed", bugs)

        # Allowed when user explicitly asks for HTML & URL
        ok_bugs = FC.detect_bugs(
            "```html\n<div class='card'>Hi</div>\n```\nSee https://example.com/docs",
            "Show me an HTML div and link the URL", [], 0, {},
        )
        self.assertNotIn("html_tag_bleed", ok_bugs)
        self.assertNotIn("unrequested_url", ok_bugs)

    def test_math_marker_bleed(self) -> None:
        self.assertIn("math_marker_bleed", FC.detect_bugs("Pick teal.\n#### teal", "Pick a random color", [], 0, {}))
        self.assertNotIn("math_marker_bleed", FC.detect_bugs("6 * 7 = 42.\n#### 42", "Calculate 6 * 7", [], 0, {}))

    def test_mojibake_allows_valid_latin_diacritics(self) -> None:
        self.assertNotIn("non_ascii_mojibake", FC.detect_bugs("Battle of Mission Santa Inés and Rémy.", "Tell me more", [], 0, {}))
        self.assertIn("non_ascii_mojibake", FC.detect_bugs("Mission Santa InÃ©s", "Tell me more", [], 0, {}))

    def test_all_six_organic_tracks_present(self) -> None:
        org = build_organic_conversations()
        tracks = {c["track"] for c in org}
        expected = {
            "organic_playful_advice",
            "organic_correction_pushback",
            "organic_numbered_anaphora",
            "organic_informal_banter",
            "organic_idioms",
            "organic_identity_memory",
        }
        self.assertEqual(tracks, expected)
        self.assertGreaterEqual(sum(1 for c in org if c["track"] == "organic_idioms"), 18)


if __name__ == "__main__":
    unittest.main()
