#!/usr/bin/env python3
"""Unit tests for scripts/eval/tier2_verifiers.py (all 25 IFEval IDs, MATH-500, EvalPlus, NIAH)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tier2_verifiers as T2  # noqa: E402


class TestTier2Verifiers(unittest.TestCase):
    def test_ifeval_all_25_constraints(self) -> None:
        cases = [
            ("keywords:existence", {"keywords": ["sun", "moon"]}, "The sun and the moon shine.", True),
            ("keywords:frequency", {"keyword": "blue", "frequency": 2, "relation": "at least"}, "Blue sky and blue sea.", True),
            ("keywords:forbidden_words", {"forbidden_words": ["bad", "ugly"]}, "A nice and lovely day.", True),
            ("keywords:letter_frequency", {"letter": "a", "let_frequency": 3, "let_relation": "at least"}, "alpha beta gamma", True),
            ("language:response_language", {"language": "en"}, "This is written in English clearly.", True),
            ("length_constraints:number_sentences", {"num_sentences": 2, "relation": "at least"}, "First sentence. Dr. Smith agreed!", True),
            ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "Para one.\n***\nPara two.", True),
            ("length_constraints:number_words", {"num_words": 4, "relation": "at least"}, "One two three four five.", True),
            ("length_constraints:nth_paragraph_first_word", {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "second"}, "First para.\n\nSecond starts here.", True),
            ("detectable_content:number_placeholders", {"num_placeholders": 2}, "Hello [name], welcome to [city].", True),
            ("detectable_content:postscript", {"postscript_marker": "P.S."}, "Bye!\nP.S. Call me later.", True),
            ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "* Item one\n* Item two", True),
            ("detectable_format:constrained_response", {}, "After thinking, My answer is yes.", True),
            ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "Read *alpha* and *beta* now.", True),
            ("detectable_format:multiple_sections", {"section_spliter": "SECTION", "num_sections": 2}, "SECTION 1\nHi\nSECTION 2\nBye", True),
            ("detectable_format:json_format", {}, '```json\n{"a": 1, "b": [2, 3]}\n```', True),
            ("detectable_format:title", {}, "<<My Great Title>>\nSome text.", True),
            ("combination:two_responses", {}, "First reply.\n******\nSecond reply.", True),
            ("combination:repeat_prompt", {"prompt_to_repeat": "Say hi"}, "Say hi to everyone!", True),
            ("startend:end_checker", {"end_phrase": "all done."}, "Everything is finished. all done.", True),
            ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"}, "THIS IS fine.", True),
            ("change_case:english_capital", {}, "ALL CAPS 123!", True),
            ("change_case:english_lowercase", {}, "all lower 123!", True),
            ("punctuation:no_comma", {}, "No commas anywhere here.", True),
            ("startend:quotation", {}, '"Wrapped in quotes."', True),
        ]
        self.assertEqual(len(cases), 25)
        for iid, kw, resp, expected in cases:
            self.assertEqual(
                T2.verify_ifeval_instruction(resp, iid, kw),
                expected,
                f"Failed constraint {iid} on {resp!r}",
            )

        # Negative checks
        self.assertFalse(T2.verify_ifeval_instruction("Has, a comma.", "punctuation:no_comma", {}))
        self.assertFalse(T2.verify_ifeval_instruction("{not json}", "detectable_format:json_format", {}))
        ok_all, flags, det = T2.verify_ifeval_prompt(
            '"ALL GOOD NOW"',
            ["startend:quotation", "change_case:english_capital", "punctuation:no_comma"],
            [{}, {}, {}],
        )
        self.assertTrue(ok_all)
        self.assertEqual(flags, [True, True, True])
        self.assertEqual(det["n_passed"], 3)

    def test_math500_boxed_and_equiv(self) -> None:
        self.assertEqual(T2.extract_math_boxed(r"Thus $\boxed{\frac{1}{2}}$"), r"\frac{1}{2}")
        self.assertEqual(T2.extract_math_boxed(r"\boxed{\dfrac{\sqrt{3}}{2}}"), r"\dfrac{\sqrt{3}}{2}")
        self.assertTrue(T2.verify_math_answer(r"Answer: \boxed{0.5}", r"\frac{1}{2}")[2])
        self.assertTrue(T2.verify_math_answer(r"Answer: \boxed{\dfrac{3}{6}}", r"1/2")[2])
        self.assertTrue(T2.verify_math_answer(r"Answer: \boxed{2\sqrt{3}}", r"\sqrt{12}")[2])
        self.assertTrue(T2.verify_math_answer(r"Answer: \boxed{45^\circ}", r"45")[2])
        self.assertFalse(T2.verify_math_answer(r"Answer: \boxed{\frac{1}{3}}", r"\frac{1}{2}")[2])

    def test_evalplus_python(self) -> None:
        prompt = "def add(a: int, b: int) -> int:\n    \"\"\"Return sum.\"\"\"\n"
        test_code = "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n"
        _, ok, reason = T2.verify_evalplus_python(prompt, "return a + b", "add", test_code, is_humaneval=True)
        self.assertTrue(ok, reason)
        _, ok2, reason2 = T2.verify_evalplus_python(prompt, "def add(a, b):\n    return a - b", "add", test_code, is_humaneval=True)
        self.assertFalse(ok2, reason2)
        _, ok3, reason3 = T2.verify_evalplus_python(prompt, "import os\nreturn 0", "add", test_code, is_humaneval=True)
        self.assertFalse(ok3)
        self.assertIn("forbidden_import", reason3)
        _, ok4, reason4 = T2.verify_evalplus_python(prompt, "while True: pass", "add", test_code, timeout_sec=0.5, is_humaneval=True)
        self.assertFalse(ok4)
        self.assertEqual(reason4, "timeout")

    def test_niah_passkey(self) -> None:
        self.assertTrue(T2.verify_niah_passkey("The secret passkey is 849201.", "849201")[2])
        self.assertFalse(T2.verify_niah_passkey("The secret passkey is 1849201.", "849201")[2])
        self.assertFalse(T2.verify_niah_passkey("I don't know.", "849201")[2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
