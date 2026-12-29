#!/usr/bin/env python3
"""Build disjoint, val-scrubbed pretraining `.siltok` shards (`plateau` or `anneal`).

Modes:
  - plateau / plateau_next / plateau_clean: Fresh unseen byte slices for constant-LR pretraining.
  - anneal / anneal_next / anneal_clean:    High-density cooldown `.siltok` + 7% SFT replay.

All modes scrub 16-word `val_v7_balanced.txt` shingles before encoding and run the
pre-flight `.siltok` header + overlap + decoded-sample audit.
"""

from __future__ import annotations

import argparse
import array
import json
import random
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import prepare_corpus_expansion as P  # noqa: E402
from _desktop_lib.siltok_recipes import (  # noqa: E402
    ANNEAL_MIX_GB,
    ANNEAL_START_FRAC,
    CLEAN_ANNEAL_MIX_GB,
    CLEAN_ANNEAL_START_FRAC,
    CLEAN_PLATEAU_MIX_GB,
    CLEAN_PLATEAU_START_FRAC,
    NEXT_ANNEAL_MIX_GB,
    NEXT_ANNEAL_START_FRAC,
    NEXT_PLATEAU_MIX_GB,
    NEXT_PLATEAU_START_FRAC,
    PLATEAU_MIX_GB,
    PLATEAU_START_FRAC,
)

PLATEAU_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave14_p1_32k.siltok"
PLATEAU_OUT_MANIFEST = P.V7_DIR / "wave14_p1_manifest.json"
NEXT_PLATEAU_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave15_p1_32k.siltok"
NEXT_PLATEAU_OUT_MANIFEST = P.V7_DIR / "wave15_p1_manifest.json"
CLEAN_PLATEAU_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave16_p2_32k.siltok"
CLEAN_PLATEAU_OUT_MANIFEST = P.V7_DIR / "wave16_p2_manifest.json"
ANNEAL_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave14_anneal_32k.siltok"
ANNEAL_OUT_MANIFEST = P.V7_DIR / "wave14_anneal_manifest.json"
NEXT_ANNEAL_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave15_anneal_32k.siltok"
NEXT_ANNEAL_OUT_MANIFEST = P.V7_DIR / "wave15_anneal_manifest.json"
CLEAN_ANNEAL_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave16_anneal_32k.siltok"
CLEAN_ANNEAL_OUT_MANIFEST = P.V7_DIR / "wave16_anneal_manifest.json"
SFT_V5_PATH = P.SFT_DIR / "sft_v7_balanced_v5.txt"
SFT_V8_PATH = P.SFT_DIR / "sft_v7_balanced_v8.jsonl"
SFT_V9_PATH = P.SFT_DIR / "sft_v7_balanced_v9.jsonl"


def load_silbpe_vocab(path: Path) -> List[bytes]:
    with path.open("rb") as f:
        hdr = struct.unpack("<Iiiiiiiii", f.read(36))
        vocab_size = int(hdr[2])
        f.read(vocab_size + 4 * vocab_size)
        lens = struct.unpack(f"<{vocab_size}i", f.read(4 * vocab_size))
        return [f.read(l) for l in lens]


def preflight_audit(siltok_path: Path, val_grams: Set[Tuple[str, ...]], n_windows: int = 200) -> Dict[str, object]:
    with siltok_path.open("rb") as f:
        magic, ver, vocab_size, dtype, n_tok = struct.unpack("<4IQ", f.read(24))
        assert magic == P.SIL_TOK_MAGIC, f"Bad magic: {hex(magic)}"
        assert ver == P.SIL_TOK_VERSION, f"Bad version: {ver}"
        assert vocab_size == 32768, f"Expected vocab=32768, got {vocab_size}"
        assert dtype == 2, f"Expected u16 dtype=2, got {dtype}"
        expected_sz = 24 + int(n_tok) * 2
        actual_sz = siltok_path.stat().st_size
        assert actual_sz == expected_sz, f"Size mismatch: {actual_sz} != {expected_sz}"

        sil_toks = load_silbpe_vocab(P.SILBPE_PATH)
        rng = random.Random(20261401)
        overlaps = 0
        decoded_samples: List[str] = []
        for wi in range(n_windows):
            pos = rng.randint(0, max(0, int(n_tok) - 257))
            f.seek(24 + pos * 2)
            raw = f.read(256 * 2)
            arr = array.array("H")
            arr.frombytes(raw)
            txt = b"".join(sil_toks[tid] if tid < len(sil_toks) else b"" for tid in arr).decode("utf-8", errors="ignore")
            words = P.WORD_RE.findall(txt.lower())
            hit = False
            if len(words) >= 16:
                for i in range(0, len(words) - 15, 4):
                    if tuple(words[i : i + 16]) in val_grams:
                        hit = True
                        break
            if hit:
                overlaps += 1
            if wi < 2:
                snip = b"".join(sil_toks[tid] if tid < len(sil_toks) else b"" for tid in arr[:120]).decode("utf-8", errors="replace")
                decoded_samples.append(snip.replace("\n", "\\n")[:360])

    print(f"[AUDIT] magic=SLTK ver={ver} vocab={vocab_size} dtype=u16 tokens={n_tok:,} | val_overlap={overlaps}/{n_windows}", flush=True)
    for idx, s in enumerate(decoded_samples):
        print(f"  [SAMPLE {idx}] {s}", flush=True)
    assert overlaps == 0, f"Pre-flight failed: {overlaps}/{n_windows} val overlaps!"
    return {"tokens": int(n_tok), "vocab_size": vocab_size, "val_overlaps": overlaps, "checked_windows": n_windows}


def _recipe_for_mode(mode: str) -> Tuple[Dict[str, float], Dict[str, float], Path, Path, Optional[Path], float, int, str, bool]:
    if mode == "plateau":
        return (PLATEAU_MIX_GB, PLATEAU_START_FRAC, PLATEAU_OUT_SILTOK, PLATEAU_OUT_MANIFEST,
                None, 0.0, 20261401, "/mnt/f/shale-data/models/shale_moe15b_v7_s2.silckpt", False)
    if mode == "plateau_next":
        return (NEXT_PLATEAU_MIX_GB, NEXT_PLATEAU_START_FRAC, NEXT_PLATEAU_OUT_SILTOK, NEXT_PLATEAU_OUT_MANIFEST,
                None, 0.0, 20261501, "/mnt/f/shale-data/models/shale_moe15b_v7_w14_p1.silckpt", False)
    if mode == "plateau_clean":
        return (CLEAN_PLATEAU_MIX_GB, CLEAN_PLATEAU_START_FRAC, CLEAN_PLATEAU_OUT_SILTOK, CLEAN_PLATEAU_OUT_MANIFEST,
                None, 0.0, 20261601, "/mnt/f/shale-data/models/shale_moe15b_v7_w15_p1.silckpt", True)
    if mode == "anneal":
        return (ANNEAL_MIX_GB, ANNEAL_START_FRAC, ANNEAL_OUT_SILTOK, ANNEAL_OUT_MANIFEST,
                SFT_V5_PATH, 0.07, 20261403, "", False)
    if mode == "anneal_next":
        return (NEXT_ANNEAL_MIX_GB, NEXT_ANNEAL_START_FRAC, NEXT_ANNEAL_OUT_SILTOK, NEXT_ANNEAL_OUT_MANIFEST,
                SFT_V8_PATH, 0.07, 20261503, "", True)
    if mode == "anneal_clean":
        return (CLEAN_ANNEAL_MIX_GB, CLEAN_ANNEAL_START_FRAC, CLEAN_ANNEAL_OUT_SILTOK, CLEAN_ANNEAL_OUT_MANIFEST,
                SFT_V9_PATH, 0.07, 20261603, "", True)
    raise ValueError(f"Unsupported mode: {mode}")


def build_siltok(
    mode: str,
    n_windows: int = 200,
    audit_only: bool = False,
    out_override: str = "",
    manifest_override: str = "",
) -> int:
    t0 = time.time()
    val_grams = P.build_val_16grams(step=4)
    mix_cfg, start_cfg, out_siltok, out_manifest, sft_path, sft_target_frac, seed, resume_from, scrub_forum = _recipe_for_mode(mode)
    if out_override:
        out_siltok = Path(out_override)
    if manifest_override:
        out_manifest = Path(manifest_override)

    mix_use = {k: v for k, v in mix_cfg.items() if (P.DOM_DIR / k).exists()}
    missing = [k for k in mix_cfg if k not in mix_use]
    if missing:
        print(f"[WARN] Missing optional domains (skipped): {missing}", flush=True)

    if audit_only:
        if not out_siltok.exists():
            raise FileNotFoundError(f"Missing .siltok for --audit-only: {out_siltok}")
        audit_info = preflight_audit(out_siltok, val_grams, n_windows=n_windows)
        manifest = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": mode,
            "siltok_path": str(out_siltok),
            "bytes": out_siltok.stat().st_size,
            "sha256": P.sha256_file(out_siltok),
            "sft_blend": str(sft_path) if sft_path else "",
            "forum_meta_scrubbed": scrub_forum,
            "audit": audit_info,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Audit-only manifest -> {out_manifest}", flush=True)
        return 0

    enc_info = P.encode_siltok_interleaved(
        out_siltok,
        mix_use,
        start_cfg,
        sft_path=sft_path,
        sft_target_frac=sft_target_frac,
        seed=seed,
        val_grams=val_grams,
        scrub_forum_meta=scrub_forum,
    )
    audit_info = preflight_audit(out_siltok, val_grams, n_windows=n_windows)

    dom_b = enc_info["per_domain_bytes"]
    tot_b = max(1, sum(dom_b.values()))
    code_se_pct = 100.0 * sum(dom_b.get(k, 0) for k in ("02_code.txt", "12_js_ts_clean.txt", "03_stackexchange.txt")) / tot_b
    math_pct = 100.0 * sum(dom_b.get(k, 0) for k in ("10_math_high_density.txt", "04_math_stem.txt")) / tot_b
    new_pct = 100.0 * sum(dom_b.get(k, 0) for k in mix_use if k[:2].isdigit() and int(k[:2]) >= 13) / tot_b
    enc_tok_s = enc_info["tokens"] / max(1e-6, enc_info["elapsed_sec"])

    if mode.startswith("plateau"):
        label = "New(13-25)" if mode in ("plateau_next", "plateau_clean") else "New(13-22)"
        print(f"[MIX] total={tot_b/P.GB:.2f} GB | Code+SE={code_se_pct:.1f}% | Math+STEM={math_pct:.1f}% | {label}={new_pct:.1f}% | forum_scrub={scrub_forum}", flush=True)
        manifest = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "resume_from": resume_from,
            "forum_meta_scrubbed": scrub_forum,
            "code_se_pct": round(code_se_pct, 2),
            "math_stem_pct": round(math_pct, 2),
            "new_domains_pct": round(new_pct, 2),
            "encode": enc_info,
            "audit": audit_info,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    else:
        sft_pct = 100.0 * dom_b.get("sft_v3", 0) / tot_b
        sft_label = sft_path.name if sft_path else "none"
        print(
            f"[ANNEAL-MIX] total={tot_b/P.GB:.2f} GB | Code+SE={code_se_pct:.1f}% | Math+STEM={math_pct:.1f}% | "
            f"New(13-25)={new_pct:.1f}% | SFT={sft_pct:.1f}% ({sft_label}) | forum_scrub={scrub_forum} | enc_speed={enc_tok_s/1e6:.2f}M tok/s",
            flush=True,
        )
        manifest = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sft_blend": str(sft_path) if sft_path else "",
            "forum_meta_scrubbed": scrub_forum,
            "code_se_pct": round(code_se_pct, 2),
            "math_stem_pct": round(math_pct, 2),
            "new_domains_pct": round(new_pct, 2),
            "sft_pct": round(sft_pct, 2),
            "encode_tok_per_sec": round(enc_tok_s, 1),
            "encode": enc_info,
            "audit": audit_info,
            "elapsed_sec": round(time.time() - t0, 1),
        }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved manifest -> {out_manifest}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build disjoint, val-scrubbed pretraining .siltok shards.")
    ap.add_argument(
        "--mode",
        choices=("plateau", "plateau_next", "plateau_clean", "anneal", "anneal_next", "anneal_clean"),
        default="anneal_clean",
        help="Shard recipe to build.",
    )
    ap.add_argument("--out", default="", help="Optional output .siltok path override.")
    ap.add_argument("--manifest", default="", help="Optional output manifest JSON path override.")
    ap.add_argument("--audit-windows", type=int, default=200, help="Number of random 256-token overlap checks.")
    ap.add_argument("--audit-only", action="store_true", help="Run pre-flight audit & write manifest on an existing .siltok shard.")
    args = ap.parse_args()
    return build_siltok(args.mode, n_windows=args.audit_windows, audit_only=args.audit_only, out_override=args.out, manifest_override=args.manifest)


if __name__ == "__main__":
    raise SystemExit(main())
