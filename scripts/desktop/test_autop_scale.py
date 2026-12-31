#!/usr/bin/env python3
"""Unit tests for AutoP (arXiv:2612.46437) pure-stdlib scaling calculator."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import autop_scale  # noqa: E402


class TestAutoPScale(unittest.TestCase):
    def test_identity_transfer(self) -> None:
        base = autop_scale.RunSpec("adamw", 256, 4, 768, 32, 64, 3e-4, 0.01, b_crit=128.0)
        res = autop_scale.compute_transfer(base, base)
        self.assertAlmostEqual(res.lr_hidden, 3e-4, places=10)
        self.assertAlmostEqual(res.lr_emb, 3e-4, places=10)
        self.assertAlmostEqual(res.wd_scaled, 0.01, places=10)
        self.assertAlmostEqual(res.batch_mult, 1.0, places=10)

    def test_mup_width_scaling_adamw(self) -> None:
        base = autop_scale.RunSpec("adamw", 256, 4, 768, 32, 64, 4e-4, 0.01)
        wide = autop_scale.RunSpec("adamw", 512, 4, 1536, 32, 64, 0.0, 0.0)
        res = autop_scale.compute_transfer(base, wide)
        self.assertAlmostEqual(res.lr_hidden, 2e-4, places=10)
        self.assertAlmostEqual(res.lr_emb, 4e-4, places=10)

    def test_batch_saturation_monotonic(self) -> None:
        base = autop_scale.RunSpec("adamw", 256, 4, 768, 32, 64, 3e-4, 0.01, b_crit=128.0)
        r64 = autop_scale.compute_transfer(base, autop_scale.RunSpec("adamw", 256, 4, 768, 64, 64, 0.0, 0.0, b_crit=128.0))
        r256 = autop_scale.compute_transfer(base, autop_scale.RunSpec("adamw", 256, 4, 768, 256, 64, 0.0, 0.0, b_crit=128.0))
        r4096 = autop_scale.compute_transfer(base, autop_scale.RunSpec("adamw", 256, 4, 768, 4096, 64, 0.0, 0.0, b_crit=128.0))
        self.assertLess(1.0, r64.batch_mult)
        self.assertLess(r64.batch_mult, r256.batch_mult)
        self.assertLess(r256.batch_mult, r4096.batch_mult)
        # Asymptote past b_crit=128 is sqrt((128+32)/32) = sqrt(5) ~ 2.236
        self.assertLess(r4096.batch_mult, 2.24)

    def test_presets_and_json_cli(self) -> None:
        script = str(Path(__file__).resolve().parent / "autop_scale.py")
        for preset in ("emb_w17", "moe_8k"):
            proc = subprocess.run([sys.executable, script, "--preset", preset, "--json"], capture_output=True, text=True, check=True)
            data = json.loads(proc.stdout)
            self.assertEqual(data["preset"], preset)
            self.assertGreater(data["result"]["lr_hidden"], 0.0)


if __name__ == "__main__":
    unittest.main()
