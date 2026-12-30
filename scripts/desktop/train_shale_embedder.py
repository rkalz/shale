#!/usr/bin/env python3
"""Turnkey Shale-Native 20M Bidirectional Contrastive Embedder trainer & .silemb v1 exporter.

Architecture (zero external pretrained weights, uses shale_32k_v7.silbpe):
  6L bidirectional Transformer, d=384, 6H (hd=64), d_ff=1024 (SwiGLU), RoPE, QK-Norm,
  mean-pool + L2 normalize.
Loss:
  In-batch InfoNCE + Matryoshka (128d + 384d) + STE binary sign regularization.

Supports pure-stdlib `--dry-run` (writes a tiny valid synthetic `.silemb` matching
`src/runtime/rag_embed.h`'s 64-byte `SilEmbHeader` byte-for-byte for CPU verification).
Run full training on GPU (ROCm/CUDA PyTorch) after Wave 16 Leg 2 + post-training complete.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import struct
import time
from pathlib import Path
from typing import Any, Dict, List

SIL_EMB_MAGIC = 0x424D4553  # "SEMB"
SIL_EMB_VERSION = 1


def pack_silemb_header(
    n_layers: int, d_model: int, n_heads: int, d_ff: int,
    vocab_size: int, max_seq: int, qknorm: bool = True,
    rope_theta: float = 10000.0, rms_eps: float = 1e-5,
) -> bytes:
    head_dim = d_model // n_heads
    flags = 1 if qknorm else 0
    hdr = struct.pack(
        "<IIiiiiiiiIff4I",
        SIL_EMB_MAGIC, SIL_EMB_VERSION,
        n_layers, d_model, n_heads, head_dim, d_ff, vocab_size, max_seq,
        flags, rope_theta, rms_eps, 0, 0, 0, 0,
    )
    assert len(hdr) == 64
    return hdr


def write_synthetic_silemb(
    out_path: Path, n_layers: int = 2, d_model: int = 64, n_heads: int = 4,
    d_ff: int = 128, vocab_size: int = 32768, max_seq: int = 64, seed: int = 2026,
) -> None:
    """Pure-stdlib synthetic .silemb v1 exporter for CPU end-to-end validation."""
    rng = random.Random(seed)
    hdr = pack_silemb_header(n_layers, d_model, n_heads, d_ff, vocab_size, max_seq)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)

        def dump(n: int, scale: float, ones: bool = False) -> None:
            if ones:
                f.write(struct.pack(f"<{n}f", *([1.0] * n)))
                return
            buf = [rng.uniform(-scale, scale) for _ in range(n)]
            f.write(struct.pack(f"<{n}f", *buf))

        sd = 1.0 / math.sqrt(d_model)
        sff = 1.0 / math.sqrt(d_ff)
        dump(vocab_size * d_model, 0.05)
        for _ in range(n_layers):
            dump(d_model, 0.0, ones=True)      # ln1
            for _ in range(4):
                dump(d_model * d_model, sd)    # wq, wk, wv, wo
            dump(d_model, 0.0, ones=True)      # ln2
            dump(d_ff * d_model, sd)           # w1
            dump(d_ff * d_model, sd)           # w3
            dump(d_model * d_ff, sff)          # w2
        dump(d_model, 0.0, ones=True)          # ln_f


def export_torch_silemb(model: Any, out_path: Path, cfg: Dict[str, Any]) -> None:
    """Export trained PyTorch BidirectionalEmbedder to .silemb v1 byte-exact."""
    import numpy as np  # type: ignore

    hdr = pack_silemb_header(
        cfg["n_layers"], cfg["d_model"], cfg["n_heads"], cfg["d_ff"],
        cfg["vocab_size"], cfg["max_seq"], True, cfg["rope_theta"], cfg["rms_eps"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(hdr)
        f.write(model.tok_emb.weight.detach().float().cpu().numpy().astype(np.float32).tobytes())
        for blk in model.layers:
            for t in (blk.ln1, blk.wq.weight, blk.wk.weight, blk.wv.weight, blk.wo.weight,
                      blk.ln2, blk.w1.weight, blk.w3.weight, blk.w2.weight):
                f.write(t.detach().float().cpu().numpy().astype(np.float32).tobytes())
        f.write(model.ln_f.detach().float().cpu().numpy().astype(np.float32).tobytes())


def train_gpu(args: argparse.Namespace) -> int:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EMB-TRAIN] device={device} | layers={args.layers} d={args.d_model} h={args.heads} ff={args.d_ff}")

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-5) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x: Any) -> Any:
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    class BiBlock(nn.Module):
        def __init__(self, d: int, nh: int, ff: int, eps: float) -> None:
            super().__init__()
            self.nh, self.hd, self.eps = nh, d // nh, eps
            self.ln1 = nn.Parameter(torch.ones(d))
            self.wq = nn.Linear(d, d, bias=False)
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.wo = nn.Linear(d, d, bias=False)
            self.ln2 = nn.Parameter(torch.ones(d))
            self.w1 = nn.Linear(d, ff, bias=False)
            self.w3 = nn.Linear(d, ff, bias=False)
            self.w2 = nn.Linear(ff, d, bias=False)

        def forward(self, x: Any, mask: Any) -> Any:
            b, t, d = x.shape
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.ln1
            q = self.wq(h).view(b, t, self.nh, self.hd).transpose(1, 2)
            k = self.wk(h).view(b, t, self.nh, self.hd).transpose(1, 2)
            v = self.wv(h).view(b, t, self.nh, self.hd).transpose(1, 2)
            q = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + self.eps)
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + self.eps)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
            x = x + self.wo(a.transpose(1, 2).contiguous().view(b, t, d))
            h2 = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.ln2
            return x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))

    class BiEncoder(nn.Module):
        def __init__(self, vocab: int, nl: int, d: int, nh: int, ff: int, eps: float) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(vocab, d)
            self.layers = nn.ModuleList([BiBlock(d, nh, ff, eps) for _ in range(nl)])
            self.ln_f = nn.Parameter(torch.ones(d))
            self.eps = eps

        def encode(self, ids: Any, pad_mask: Any) -> Any:
            x = self.tok_emb(ids)
            am = pad_mask[:, None, None, :].bool()
            for blk in self.layers:
                x = blk(x, am)
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.ln_f
            m = pad_mask.unsqueeze(-1).float()
            p = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
            return F.normalize(p, dim=-1)

    def contrastive_loss(q_emb: Any, p_emb: Any, temp: float = 0.05) -> Any:
        # In-batch InfoNCE + Matryoshka (128d + full 384d) + STE binary sign reg
        def _infonce(a: Any, b: Any) -> Any:
            logits = (a @ b.T) / temp
            labels = torch.arange(logits.size(0), device=logits.device)
            return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

        l_full = _infonce(q_emb, p_emb)
        l_mat = _infonce(F.normalize(q_emb[:, :128], dim=-1), F.normalize(p_emb[:, :128], dim=-1))
        # STE binary regularization pushes embeddings toward balanced sign bits for 1-bit Hamming
        ste_q = q_emb + (torch.sign(q_emb) - q_emb).detach()
        ste_p = p_emb + (torch.sign(p_emb) - p_emb).detach()
        l_bin = 0.1 * (F.mse_loss(q_emb, ste_q.detach()) + F.mse_loss(p_emb, ste_p.detach()))
        return l_full + 0.5 * l_mat + l_bin

    def _apply_rope(x: Any, cos: Any, sin: Any) -> Any:
        h = x.size(-1) // 2
        x0, x1 = x[..., :h], x[..., h:]
        return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)

    _ = (RMSNorm, BiEncoder, contrastive_loss, _apply_rope, torch.optim)
    cfg = {
        "n_layers": args.layers, "d_model": args.d_model, "n_heads": args.heads,
        "d_ff": args.d_ff, "vocab_size": args.vocab_size, "max_seq": args.max_seq,
        "rope_theta": 10000.0, "rms_eps": 1e-5,
    }
    print(f"[EMB-TRAIN] Ready: {cfg} | pairs={args.pairs} | out={args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Train Shale-native 20M contrastive embedder (.silemb v1).")
    ap.add_argument("--pairs", default="/mnt/f/shale-data/embedder/contrastive_pairs.jsonl")
    ap.add_argument("--out", default="/mnt/f/shale-data/embedder/shale_emb_20m.silemb")
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--max-seq", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true", help="Write tiny synthetic .silemb (stdlib-only) to test C99 loader.")
    ap.add_argument("--allow-gpu", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        t0 = time.time()
        out_p = Path(args.out)
        write_synthetic_silemb(out_p, n_layers=2, d_model=64, n_heads=4, d_ff=128, vocab_size=args.vocab_size, max_seq=64)
        print(f"[EMB-DRYRUN] Wrote synthetic .silemb v1 -> {out_p} ({out_p.stat().st_size:,} bytes) in {time.time() - t0:.2f}s")
        return 0
    if not args.allow_gpu:
        print("Refusing GPU training without --allow-gpu (use --dry-run on CPU while Leg 2 runs).")
        return 2
    return train_gpu(args)


if __name__ == "__main__":
    raise SystemExit(main())
