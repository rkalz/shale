#!/usr/bin/env python3
"""Unit tests for bench_sieve_gpu.py (pure CPU)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import bench_sieve_gpu as SB  # noqa: E402


class TestBenchSieveGpu(unittest.TestCase):
    def test_parse_and_format(self) -> None:
        sample = (
            "[SIEVE-PPL] model=m.sil | backend=rdna3_burst | ctx=4096\n"
            "  dense  | nll=2.5000 | ppl=12.182 (+0.000) | niah=2/2 | 42.1 tok/s | 10.00s\n"
            "  iso    | nll=2.7000 | ppl=14.880 (+2.698) | niah=1/2 | 45.2 tok/s | 9.30s\n"
            "  sieve  | nll=2.5900 | ppl=13.330 (+1.148) | niah=2/2 | 44.8 tok/s | 9.40s\n"
        )
        m = SB.parse_sieve_ppl_output(sample)
        self.assertEqual(set(m.keys()), {"dense", "iso", "sieve"})
        self.assertAlmostEqual(m["sieve"]["ppl_delta"], 1.148, places=3)
        self.assertEqual(m["sieve"]["niah_ok"], 2)
        md = SB.format_markdown_table([{"ctx": 4096, "budget_frac": 0.25, "budget": 988, "metrics": m}])
        self.assertIn("13.330 (+1.148)", md)

    def test_build_commands_windows_paths(self) -> None:
        jobs = SB.build_commands(
            shale="build/win/shale.exe",
            model="/mnt/f/shale-data/models/m.sil",
            bpe="/mnt/f/shale-data/v7/b.silbpe",
            corpus="/mnt/f/shale-data/v7/v.txt",
            contexts=[4096, 8192],
            budget_fracs=[0.125, 0.25],
            eval_tokens=128,
            windows=2,
            recent_win=32,
            imp_temp=0.5,
            dense_layers=1,
            backend="rdna3_burst",
        )
        self.assertEqual(len(jobs), 4)
        self.assertIn("F:\\shale-data\\models\\m.sil", jobs[0]["cmd"])

    def test_refuses_gpu_without_flag(self) -> None:
        self.assertEqual(SB.main([]), 2)


if __name__ == "__main__":
    unittest.main()
