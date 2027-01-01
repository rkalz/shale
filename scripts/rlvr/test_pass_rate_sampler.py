#!/usr/bin/env python3
"""Unit tests for pass-rate-aware RLVR rollout allocation (arXiv:2612.47910)."""

from __future__ import annotations

import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_RLVR_DIR = str(Path(__file__).resolve().parent)
if _RLVR_DIR not in sys.path:
    sys.path.insert(0, _RLVR_DIR)

from _rlvr_lib.pass_rate_sampler import PassRateTracker  # noqa: E402


class TestPassRateSampler(unittest.TestCase):
    def test_informative_outranks_dead_and_unseen_competitive(self) -> None:
        tr = PassRateTracker()
        tr.record_group("gsm8k:inf", 4, 8, True, rnd=1)
        tr.record_group("gsm8k:z0", 0, 8, False, rnd=1)
        tr.record_group("gsm8k:z0", 0, 8, False, rnd=2)
        tr.record_group("gsm8k:z1", 8, 8, False, rnd=1)
        tr.record_group("gsm8k:z1", 8, 8, False, rnd=2)

        self.assertGreater(tr.weight("gsm8k:inf", 3), tr.weight("gsm8k:new", 3))
        self.assertEqual(tr.weight("gsm8k:new", 3), 1.0)
        self.assertLess(tr.weight("gsm8k:z0", 3), 0.1)
        self.assertLess(tr.weight("gsm8k:z1", 3), 0.1)

        pool = [
            ("gsm8k", {"id": "inf"}),
            ("gsm8k", {"id": "z0"}),
            ("gsm8k", {"id": "z1"}),
            ("gsm8k", {"id": "new"}),
        ]
        rng = random.Random(2026)
        first_hits = {"inf": 0, "z0": 0, "z1": 0, "new": 0}
        for _ in range(400):
            ordered = tr.order_pool(pool, rng, rnd=3, enabled=True)
            first_hits[ordered[0][1]["id"]] += 1
        self.assertGreater(first_hits["inf"], first_hits["z0"] * 5)
        self.assertGreater(first_hits["inf"], first_hits["z1"] * 5)
        self.assertGreater(first_hits["new"], first_hits["z0"] * 3)

    def test_dead_prompt_recovery_after_four_rounds(self) -> None:
        tr = PassRateTracker()
        tr.record_group("math:hard", 0, 8, False, rnd=1)
        tr.record_group("math:hard", 0, 8, False, rnd=2)
        w_soon = tr.weight("math:hard", 3)
        w_later = tr.weight("math:hard", 6)
        w_stale = tr.weight("math:hard", 12)
        self.assertGreater(w_later, w_soon)
        self.assertAlmostEqual(w_stale, 0.60, places=5)

    def test_order_claim_pairs_keeps_pairs_adjacent(self) -> None:
        tr = PassRateTracker()
        claims = [
            ("claim_tf", {"id": "p1_t", "pair_id": "p1", "expected_truth": True}),
            ("claim_tf", {"id": "p2_t", "pair_id": "p2", "expected_truth": True}),
            ("claim_tf", {"id": "p1_f", "pair_id": "p1", "expected_truth": False}),
            ("claim_tf", {"id": "p2_f", "pair_id": "p2", "expected_truth": False}),
        ]
        tr.record_group("claim_tf:p1_t", 4, 8, True, rnd=1)
        tr.record_group("claim_tf:p1_f", 4, 8, True, rnd=1)
        tr.record_group("claim_tf:p2_t", 0, 8, False, rnd=1)
        tr.record_group("claim_tf:p2_f", 0, 8, False, rnd=1)
        ordered = tr.order_claim_pairs(claims, random.Random(7), rnd=2, enabled=True)
        self.assertEqual(ordered[0][1]["pair_id"], ordered[1][1]["pair_id"])
        self.assertEqual(ordered[2][1]["pair_id"], ordered[3][1]["pair_id"])

    def test_save_load_and_summary(self) -> None:
        tr = PassRateTracker()
        tr.record_group("gsm8k:a", 4, 8, True, rnd=1)
        tr.record_group("gsm8k:b", 0, 8, False, rnd=1)
        tr.record_group("mbpp:c", 8, 8, False, rnd=1)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pr.json"
            tr.save(p)
            loaded = PassRateTracker.load(p)
        sm = loaded.summary()
        self.assertEqual(sm["seen"], 3)
        self.assertEqual(sm["informative"], 1)
        self.assertEqual(sm["dead_zero"], 1)
        self.assertEqual(sm["dead_full"], 1)
        self.assertAlmostEqual(sm["mean_p"], 0.5, places=5)

    def test_run_rlvr_grpo_dry_run_two_rounds(self) -> None:
        repo = Path(__file__).resolve().parents[2]
        rlvr_dir = Path("/mnt/f/shale-data/rlvr")
        if not rlvr_dir.exists():
            self.skipTest("F:\\shale-data\\rlvr not mounted")
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [
                    sys.executable, str(repo / "scripts" / "rlvr" / "run_rlvr_grpo.py"),
                    "--shale", "build/win/shale.exe",
                    "--bpe", "/mnt/f/shale-data/v7/shale_32k_v7.silbpe",
                    "--rlvr-dir", str(rlvr_dir),
                    "--out-dir", td,
                    "--rounds", "2",
                    "--prompts-per-round", "8",
                    "--group-size", "4",
                    "--dry-run",
                ],
                cwd=str(repo),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout)
            self.assertIn("[PASS-RATE]", proc.stdout)


if __name__ == "__main__":
    unittest.main()
