#!/usr/bin/env python3
"""Pure-stdlib AutoP (arXiv:2612.46437) maximal-balance scaling calculator for Shale.

Transfers calibrated init/LR/WD hyperparameters across width, depth, context length,
and batch size under AdamW (contrastive .silemb embedder) or NorMuon (MoE backbones).
Zero external dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class RunSpec:
    optimizer: str
    d_model: int
    n_layers: int
    d_ff: int
    batch: int
    seq_len: int
    lr: float
    wd: float
    b_crit: float = 256.0
    grad_accum: int = 1
    dataset_size: int = 0
    epochs: float = 2.5


@dataclass(frozen=True)
class TransferResult:
    optimizer: str
    lr_hidden: float
    lr_emb: float
    wd_scaled: float
    batch_mult: float
    width_mult: float
    aspect_mult: float
    ctx_mult: float
    init_resid_std: float
    eff_batch_base: int
    eff_batch_target: int
    tokens_per_step_base: int
    tokens_per_step_target: int
    suggested_iters: int
    warmup_iters: int
    notes: List[str]


def compute_transfer(base: RunSpec, target: RunSpec) -> TransferResult:
    opt = target.optimizer.lower()
    if opt not in ("adamw", "normuon"):
        raise ValueError(f"Unsupported optimizer: {target.optimizer}")
    eff_b = max(1, base.batch * max(1, base.grad_accum))
    eff_t = max(1, target.batch * max(1, target.grad_accum))
    tok_b = eff_b * max(1, base.seq_len)
    tok_t = eff_t * max(1, target.seq_len)
    b_crit = max(1.0, float(target.b_crit))

    # Critical-batch saturated sqrt scaling (interpolates sqrt(B) -> 1.0 past b_crit)
    batch_mult = math.sqrt((eff_t / eff_b) * ((eff_b + b_crit) / (eff_t + b_crit)))
    ctx_mult = 1.0 / math.sqrt(max(1, target.seq_len) / max(1, base.seq_len))
    init_resid_std = 1.0 / math.sqrt(2.0 * max(1, target.n_layers))

    notes: List[str] = []
    if opt == "adamw":
        # muP width transfer: hidden LR ~ 1/d, embedding LR stays width-invariant
        width_mult = float(base.d_model) / float(target.d_model)
        aspect_mult = 1.0
        lr_hidden = base.lr * width_mult * batch_mult * ctx_mult
        lr_emb = base.lr * batch_mult * ctx_mult
        notes.append("AdamW muP: hidden LR scales by d_base/d_target; tok_emb stays width-invariant.")
    else:
        # AutoP NorMuon: 2D matrix updates normalized per step; scale by aspect ratio & batch saturation
        width_mult = 1.0
        base_ar = math.sqrt(max(1.0, float(base.d_ff) / float(base.d_model)))
        tgt_ar = math.sqrt(max(1.0, float(target.d_ff) / float(target.d_model)))
        aspect_mult = tgt_ar / base_ar
        lr_hidden = base.lr * aspect_mult * batch_mult * ctx_mult
        lr_emb = base.lr * (float(base.d_model) / float(target.d_model)) * batch_mult * ctx_mult
        notes.append("NorMuon AutoP: 2D LR scales by sqrt(ff/d) ratio * saturated batch_mult * ctx_mult.")

    # Constant effective weight decay per epoch / token budget: wd * lr ~ const
    wd_scaled = base.wd * (eff_t / eff_b) * (base.lr / max(lr_hidden, 1e-12))
    wd_scaled = max(0.0, min(0.2, wd_scaled))

    suggested_iters = 0
    if target.dataset_size > 0:
        suggested_iters = max(1, int(round((target.dataset_size * target.epochs) / eff_t)))
    warmup_iters = max(1, min(200, suggested_iters // 20)) if suggested_iters > 0 else 100

    return TransferResult(
        optimizer=opt,
        lr_hidden=lr_hidden,
        lr_emb=lr_emb,
        wd_scaled=wd_scaled,
        batch_mult=batch_mult,
        width_mult=width_mult,
        aspect_mult=aspect_mult,
        ctx_mult=ctx_mult,
        init_resid_std=init_resid_std,
        eff_batch_base=eff_b,
        eff_batch_target=eff_t,
        tokens_per_step_base=tok_b,
        tokens_per_step_target=tok_t,
        suggested_iters=suggested_iters,
        warmup_iters=warmup_iters,
        notes=notes,
    )


PRESETS: Dict[str, tuple[RunSpec, RunSpec, str]] = {
    "emb_w17": (
        RunSpec("adamw", d_model=256, n_layers=4, d_ff=768, batch=32, seq_len=64,
                lr=3.0e-4, wd=0.01, b_crit=128.0, dataset_size=254085, epochs=2.5),
        RunSpec("adamw", d_model=384, n_layers=6, d_ff=1024, batch=256, seq_len=128,
                lr=0.0, wd=0.0, b_crit=128.0, dataset_size=737054, epochs=2.5),
        "Wave 16 shale_emb_v1 (4L/d=256/B=32/S=64) -> Wave 17 GPU (6L/d=384/B=256/S=128, 737K triplets)",
    ),
    "moe_8k": (
        RunSpec("normuon", d_model=1024, n_layers=24, d_ff=256, batch=1, seq_len=4096,
                lr=2.5e-4, wd=0.1, b_crit=32.0, grad_accum=16),
        RunSpec("normuon", d_model=1024, n_layers=24, d_ff=256, batch=1, seq_len=8192,
                lr=0.0, wd=0.0, b_crit=32.0, grad_accum=8),
        "Wave 16 MoE-1.5B cooldown (S=4096, B=1, ga=16) -> Wave 17 8K context (S=8192, B=1, ga=8)",
    ),
}


def format_report(label: str, base: RunSpec, target: RunSpec, res: TransferResult, preset: str = "") -> str:
    lines = [
        f"[AUTOP] {label}",
        f"  base:   {base.optimizer} L={base.n_layers} d={base.d_model} ff={base.d_ff} effB={res.eff_batch_base} S={base.seq_len} ({res.tokens_per_step_base:,} tok/step) lr={base.lr:.2e} wd={base.wd:.4f}",
        f"  target: {target.optimizer} L={target.n_layers} d={target.d_model} ff={target.d_ff} effB={res.eff_batch_target} S={target.seq_len} ({res.tokens_per_step_target:,} tok/step)",
        f"  mults:  width={res.width_mult:.4f} aspect={res.aspect_mult:.4f} batch={res.batch_mult:.4f} ctx={res.ctx_mult:.4f} (b_crit={target.b_crit:g})",
        f"  scaled: lr_hidden={res.lr_hidden:.2e} | lr_emb={res.lr_emb:.2e} | wd={res.wd_scaled:.4f} | resid_init_std={res.init_resid_std:.4f}",
    ]
    if res.suggested_iters > 0:
        lines.append(f"  sched:  suggested_iters={res.suggested_iters:,} ({target.epochs:g} ep on {target.dataset_size:,} rows) | warmup={res.warmup_iters}")
    for n in res.notes:
        lines.append(f"  note:   {n}")
    if preset == "emb_w17":
        lines.append(
            "  cmd:    build\\win\\shale.exe --train-embedder "
            "F:\\shale-data\\embedder\\triplets_1m_train_32k.bin "
            "F:\\shale-data\\embedder\\triplets_1m_val_32k.bin "
            "F:\\shale-data\\embedder\\shale_emb_v1_6l.silemb "
            f"--gpu --layers {target.n_layers} --d-model {target.d_model} --heads 6 --d-ff {target.d_ff} "
            f"--max-seq {target.seq_len} --batch {target.batch} --iters {res.suggested_iters} "
            f"--lr {res.lr_hidden:.2e} --wd {res.wd_scaled:.4f} --mat-w 0.6 --bin-w 0.1 --lowercase"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="AutoP (arXiv:2612.46437) LR/WD/init transfer calculator.")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="emb_w17")
    ap.add_argument("--opt", choices=["adamw", "normuon"], default="")
    ap.add_argument("--d-model", type=int, default=0)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--d-ff", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=0)
    ap.add_argument("--b-crit", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=0.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    base, target, label = PRESETS[args.preset]
    if any([args.opt, args.d_model, args.layers, args.d_ff, args.batch, args.grad_accum, args.seq_len, args.b_crit, args.epochs]):
        target = RunSpec(
            optimizer=args.opt or target.optimizer,
            d_model=args.d_model or target.d_model,
            n_layers=args.layers or target.n_layers,
            d_ff=args.d_ff or target.d_ff,
            batch=args.batch or target.batch,
            seq_len=args.seq_len or target.seq_len,
            lr=0.0,
            wd=0.0,
            b_crit=args.b_crit or target.b_crit,
            grad_accum=args.grad_accum or target.grad_accum,
            dataset_size=target.dataset_size,
            epochs=args.epochs or target.epochs,
        )
    res = compute_transfer(base, target)
    if args.json:
        print(json.dumps({"preset": args.preset, "label": label, "base": asdict(base), "target": asdict(target), "result": asdict(res)}, indent=2))
    else:
        print(format_report(label, base, target, res, preset=args.preset))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
