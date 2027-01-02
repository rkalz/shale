#!/usr/bin/env python3
"""Unit tests for HARP calibration-free MoE concentration analyzer."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

_EVAL_DIR = str(Path(__file__).resolve().parent)
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)

import audit_moe_harp as H  # noqa: E402


def _write_tiny_t158_moe(path: Path, n_exp: int = 4, d_model: int = 80, d_ff_exp: int = 192) -> None:
    vocab, n_layers, n_heads, n_kv, head_dim = 16, 1, 2, 1, 40
    qdim = n_heads * head_dim
    kvdim = n_kv * head_dim
    first_moe = 0
    d_ff_shared = 0
    arch_flags = (1 << 7) | (1 << 6)  # SIL_FLAG_MOE | SIL_FLAG_FP16_HEAD
    ng = d_model // 5

    def put_t158(buf: bytearray, rows: int, cols: int, byte_val: int, scale_f: float) -> None:
        pcols = ((cols + 79) // 80) * 80
        buf.extend(bytes([byte_val]) * (rows * (pcols // 5)))
        sc_u16 = struct.unpack("<H", struct.pack("<e", scale_f))[0]
        buf.extend(struct.pack("<" + "H" * rows, *([sc_u16] * rows)))

    buf = bytearray()
    buf.extend(struct.pack(
        "<IIIIIIIIIIffIIII",
        H.SIL_MAGIC, 1, vocab, d_model, n_layers, n_heads, n_kv, head_dim,
        d_ff_exp, 64, 10000.0, 1e-5, H.SIL_QUANT_T158, 1, 0, arch_flags,
    ))
    buf.extend(struct.pack("<iiiiiiii", n_exp, 2, d_ff_exp, d_ff_shared, first_moe, 0, 0, 0))
    buf.extend(b"\x00" * (vocab * d_model * 2))  # tied fp16 emb
    buf.extend(b"\x00" * (d_model * 4))  # rms_final
    buf.extend(b"\x00" * (d_model * 8))  # rms_att, rms_ffn
    put_t158(buf, qdim, d_model, 0, 0.1)
    put_t158(buf, kvdim, d_model, 0, 0.1)
    put_t158(buf, kvdim, d_model, 0, 0.1)
    put_t158(buf, d_model, qdim, 0, 0.1)
    buf.extend(b"\x00" * ((n_exp * d_model + n_exp) * 4))  # router
    for e in range(n_exp):
        sc = 0.05 if e == 0 else (0.20 if e == 1 else (0.80 if e == 2 else 0.10))
        put_t158(buf, d_ff_exp, d_model, 0, sc)
        put_t158(buf, d_ff_exp, d_model, 0, sc)
        put_t158(buf, d_model, d_ff_exp, 0, sc)
    assert ng == 16
    path.write_bytes(bytes(buf))


class TestAuditMoeHarp(unittest.TestCase):
    def test_gini_and_top50(self) -> None:
        unif = [1.0] * 100
        skew = [10.0] * 10 + [0.1] * 90
        self.assertAlmostEqual(H.gini_coeff(unif), 0.0, places=5)
        self.assertGreater(H.gini_coeff(skew), 0.80)
        self.assertAlmostEqual(H.top_frac_energy(unif, 0.5), 0.5, places=5)
        self.assertGreater(H.top_frac_energy(skew, 0.5), 0.99)

    def test_tiny_t158_moe_eof_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tiny.sil"
            _write_tiny_t158_moe(p, n_exp=4, d_model=80, d_ff_exp=192)
            info, scores = H.analyze_sil_moe(p)
        self.assertEqual(info["n_experts"], 4)
        self.assertEqual(len(scores), 4)
        self.assertGreater(info["moe_layers"][0]["experts"][2]["layer_energy_share"], 0.90)

    def test_allocate_harp_tiers_budget_and_gain(self) -> None:
        scores = {
            (0, 0): [10.0] * 64 + [0.01] * 192,
            (0, 1): [4.0] * 128 + [0.5] * 128,
            (0, 2): [0.2] * 256,
            (0, 3): [0.1] * 256,
            (0, 4): [12.0] * 192 + [0.01] * 64,
            (0, 5): [0.15] * 256,
        }
        alloc = H.allocate_harp_tiers(scores, d_ff=256, keep_ratio=0.5, tiers=(64, 128, 192))
        self.assertEqual(sum(alloc["widths"].values()), 128 * 6)
        for w in alloc["widths"].values():
            self.assertEqual(w % 64, 0)
        self.assertGreater(alloc["harp_retained_frac"], alloc["uniform_retained_frac"])


if __name__ == "__main__":
    unittest.main()
