#!/usr/bin/env python3
"""Unit tests for scripts/desktop/prepare_ifeval_constraints.py."""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
_EVAL_DIR = str(Path(__file__).resolve().parent.parent / "eval")
for _p in (_THIS_DIR, _EVAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _eval_lib.tier2_ifeval import verify_ifeval_prompt  # noqa: E402
from prepare_ifeval_constraints import (  # noqa: E402
    CONSTRAINT_KINDS,
    _make_one_task,
    build_ifeval_constraint_datasets,
)


def _synth_topics(n: int = 20) -> list[dict]:
    return [
        {
            "title": f"Mechanism {i}",
            "sents": [
                f"Mechanism {i} describes a classical physical principle observed across multiple laboratory experiments.",
                f"Researchers measure energy transfer efficiency using calibrated instruments and repeating trials carefully.",
                f"Modern engineering applications rely on this relationship for thermal regulation and stable structural design.",
                f"Historical records show independent discoveries across several scientific academies during the nineteenth century.",
            ],
        }
        for i in range(n)
    ]


class TestPrepareIfevalConstraints(unittest.TestCase):
    def test_every_constraint_kind_passes_ifeval_verifier(self) -> None:
        topics = _synth_topics(5)
        rng = random.Random(101)
        for kind in CONSTRAINT_KINDS:
            res = _make_one_task(topics[0], kind, rng)
            self.assertIsNotNone(res, f"Kind {kind} returned None")
            assert res is not None
            prompt, resp, iids, kws = res
            ok, flags, _ = verify_ifeval_prompt(resp, iids, kws)
            self.assertTrue(ok, f"Kind {kind} failed verifier: flags={flags} prompt={prompt!r} resp={resp!r}")

    def test_disjoint_sft_and_rlvr_and_leak_filter(self) -> None:
        topics = _synth_topics(30)
        sft, rlvr, counts = build_ifeval_constraint_datasets(
            topics, n_sft=40, n_rlvr=20, seed=7, is_leaking=lambda s: "Mechanism 0" in s
        )
        self.assertEqual(len(sft), 40)
        self.assertEqual(len(rlvr), 20)
        self.assertGreaterEqual(len(counts), 12)
        sft_prompts = {r["prompt"] for r in sft}
        rlvr_prompts = {r["prompt"] for r in rlvr}
        self.assertTrue(sft_prompts.isdisjoint(rlvr_prompts))
        self.assertFalse(any("Mechanism 0" in p for p in sft_prompts | rlvr_prompts))

    def test_rlvr_prompt_and_fs_opsd_ref_wiring(self) -> None:
        rlvr_dir = str(Path(__file__).resolve().parent.parent / "rlvr")
        if rlvr_dir not in sys.path:
            sys.path.insert(0, rlvr_dir)
        from _rlvr_lib.fs_opsd_helper import build_privileged_prompt
        from _rlvr_lib.grpo_rollout import generate_mock_rollouts, make_prompt

        topics = _synth_topics(10)
        _sft, rlvr, _counts = build_ifeval_constraint_datasets(topics, n_sft=4, n_rlvr=20, seed=13)
        self.assertTrue(rlvr)
        for item in rlvr:
            p = make_prompt("ifeval_c", item, think_mode=True)
            self.assertIn("<think>...</think>", p)
            self.assertTrue(p.endswith("\nAssistant: "))
            priv = build_privileged_prompt("ifeval_c", item, p)
            self.assertIsNotNone(priv)
            self.assertIn("[Self-Teacher Reference]", str(priv))
        mock = generate_mock_rollouts([("ifeval_c", rlvr[0])], g=4, think_mode=True)
        comps = mock[rlvr[0]["id"]]
        ok0, _f0, _d0 = verify_ifeval_prompt(comps[0].split("</think>\n", 1)[1], rlvr[0]["instruction_id_list"], rlvr[0]["kwargs"])
        ok1, _f1, _d1 = verify_ifeval_prompt(comps[1].split("</think>\n", 1)[1], rlvr[0]["instruction_id_list"], rlvr[0]["kwargs"])
        self.assertTrue(ok0)
        self.assertFalse(ok1)


if __name__ == "__main__":
    unittest.main()
