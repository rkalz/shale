#!/usr/bin/env python3
"""Unit tests for prepare_wave18_anneal_siltok.py (pure CPU, no external data)."""

from __future__ import annotations

import array
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import prepare_wave18_8k_siltok as W18  # noqa: E402
import prepare_wave18_anneal_siltok as WA  # noqa: E402


class TestPrepareWave18Anneal(unittest.TestCase):
    def test_interleave_preserves_tokens_and_eos_boundaries(self) -> None:
        pre = array.array("H", [1, 2, 3, 0, 4, 5, 0, 6, 7, 8, 0, 9, 10, 0])
        sft = array.array("H", [20, 21, 0, 30, 31, 0])
        out = WA.interleave_eos_chunks(pre, sft, chunk_toks=4, eos_id=0)
        self.assertEqual(len(out), len(pre) + len(sft))
        self.assertEqual(out.count(0), pre.count(0) + sft.count(0))
        self.assertEqual(out[-1], 0)
        # Ensure SFT tokens are interleaved rather than only appended at the end
        self.assertIn(20, out[: len(pre)])

    def test_read_sltk_meta_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.siltok"
            arr = array.array("H", [11, 12, 0, 13, 14, 0])
            with p.open("wb") as f:
                W18.write_sltk_header(f, 32768, len(arr))
                arr.tofile(f)
            hlen, vsz, ntok = WA.read_sltk_meta(p)
            self.assertEqual(vsz, 32768)
            self.assertEqual(ntok, len(arr))
            self.assertEqual(hlen + ntok * 2, p.stat().st_size)

    def test_encode_sft_pool_mock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "s.jsonl"
            p.write_text('{"prompt":"hi","response":"hello"}\n{"prompt":"bye","response":"world"}\n', encoding="utf-8")
            arr, info = WA.encode_sft_pool([p], target_tokens=10, encode_fn=lambda ts: [[5, 6, 7] for _ in ts], max_epochs=2)
            self.assertEqual(info["docs_pool"], 2)
            self.assertGreaterEqual(len(arr), 8)
            self.assertEqual(arr[-1], 0)


if __name__ == "__main__":
    unittest.main()
