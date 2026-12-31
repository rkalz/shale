#!/usr/bin/env python3
"""CI-safe unit tests for scripts/desktop/prepare_wave18_8k_siltok.py."""

from __future__ import annotations

import array
import struct
import sys
import tempfile
import unittest
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import prepare_wave18_8k_siltok as W18  # noqa: E402


class TestPrepareWave188kSiltok(unittest.TestCase):
    def test_chunk_long_8k_preserves_paragraphs_and_caps(self) -> None:
        p1 = "Alpha paragraph sentence one. " * 120
        p2 = "Beta paragraph sentence two. " * 120
        p3 = "Gamma paragraph sentence three. " * 120
        text = "\n\n".join((p1, p2, p3))
        chunks = W18.chunk_long_8k(text, seg_chars=4000, max_chunks=2, min_chars=500)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("Alpha"))
        self.assertTrue(chunks[1].startswith("Beta"))
        self.assertTrue(all(500 <= len(c) <= 4000 for c in chunks))

    def test_excluded_se_sites(self) -> None:
        for bad in (
            "diy.stackexchange.com",
            "cooking.stackexchange.com",
            "chemistry.stackexchange.com",
            "law.stackexchange.com",
            "math.meta.stackexchange.com",
            "meta.mathoverflow.net",
            "",
        ):
            self.assertTrue(W18.is_excluded_se_site(bad), f"Expected excluded: {bad!r}")
        for good in ("math.stackexchange.com", "physics.stackexchange.com", "cs.stackexchange.com", "blender.stackexchange.com"):
            self.assertFalse(W18.is_excluded_se_site(good), f"Expected kept: {good!r}")

    def test_shingle_overlap_ignores_osi_boilerplate(self) -> None:
        grams: set[tuple[str, ...]] = set()
        eval_txt = (
            "The quick brown fox jumps over the lazy dog while observing spectral lines "
            "from distant binary star systems in the northern sky."
        )
        osi_txt = (
            "Licensed under the Apache License Version 2.0 you may not use this file "
            "except in compliance with the License you may obtain a copy of the License."
        )
        skipped = W18.add_text_16grams(eval_txt + "\n" + osi_txt, grams, step=1)
        self.assertGreater(skipped, 0)
        self.assertTrue(W18.has_16gram_overlap(eval_txt, grams, step=1))
        self.assertFalse(W18.has_16gram_overlap(osi_txt, grams, step=1))

    def test_encode_w18_siltok_header_and_eos_boundaries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="shale_w18_") as td:
            root = Path(td)
            d1 = root / "d1.txt"
            d1.write_text("First document body\n<|endoftext|>\nSecond document body\n<|endoftext|>\n", encoding="utf-8")
            d2 = root / "d2.txt"
            d2.write_text("Third document\n<|endoftext|>\n", encoding="utf-8")
            out_tok = root / "out.siltok"
            info = W18.encode_w18_siltok(
                [d1, d2],
                out_tok,
                n_buckets=4,
                batch_size=2,
                encode_fn=lambda batch: [[10 + i for i in range(len(s.split()))] for s in batch],
            )
            self.assertEqual(info["docs"], 3)
            self.assertEqual(info["tokens"], 3 + 3 + 2 + 3)  # 8 tokens + 3 EOS
            raw = out_tok.read_bytes()
            magic, ver, vocab, dtype, n_tok = struct.unpack("<4IQ", raw[:24])
            self.assertEqual(magic, W18.P.SIL_TOK_MAGIC)
            self.assertEqual(ver, W18.P.SIL_TOK_VERSION)
            self.assertEqual(vocab, 32768)
            self.assertEqual(dtype, 2)
            self.assertEqual(n_tok, 11)
            arr = array.array("H")
            arr.frombytes(raw[24:])
            self.assertEqual(arr.count(0), 3)


if __name__ == "__main__":
    unittest.main()
