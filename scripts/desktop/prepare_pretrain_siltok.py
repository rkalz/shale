#!/usr/bin/env python3
"""Build disjoint, val-scrubbed pretraining `.siltok` shards (`plateau` or `anneal`).

Modes:
  - plateau: Fresh unseen byte slices resuming from the 26K constant-LR checkpoint
             (`shale_moe15b_v7_s2.silckpt`), keeping >=10% code+SE floor and adding
             MIT-clean domains 13-22.
  - anneal:  High-density cooldown `.siltok` using disjoint tail slices (`0.74`) on
             core domains 01-12, full fresh domains 13-24 (including `22_us_law`,
             `23_medicine_biomed`, `24_econ_finance_stem`), and 7% SFT v5 replay.

Both modes scrub all 16-word `val_v7_balanced.txt` shingles before encoding and run
the 200-window pre-flight `.siltok` header + overlap + decoded-sample audit.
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

PLATEAU_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave14_p1_32k.siltok"
PLATEAU_OUT_MANIFEST = P.V7_DIR / "wave14_p1_manifest.json"
NEXT_PLATEAU_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave15_p1_32k.siltok"
NEXT_PLATEAU_OUT_MANIFEST = P.V7_DIR / "wave15_p1_manifest.json"
ANNEAL_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave14_anneal_32k.siltok"
ANNEAL_OUT_MANIFEST = P.V7_DIR / "wave14_anneal_manifest.json"
NEXT_ANNEAL_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave15_anneal_32k.siltok"
NEXT_ANNEAL_OUT_MANIFEST = P.V7_DIR / "wave15_anneal_manifest.json"
CLEAN_PLATEAU_OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave16_p2_32k.siltok"
CLEAN_PLATEAU_OUT_MANIFEST = P.V7_DIR / "wave16_p2_manifest.json"
SFT_V5_PATH = P.SFT_DIR / "sft_v7_balanced_v5.txt"
SFT_V8_PATH = P.SFT_DIR / "sft_v7_balanced_v8.jsonl"

# Strictly fresh unseen byte slices across domains 01-22:
#   Code+SE:   1.45 GB (~22.6%)  [hard >=10% floor easily cleared]
#   Math+STEM: 1.60 GB (~24.9%)
#   Core Web/OER/Wiki/Papers/Books/Everyday: 3.00 GB (~46.7%)
#   New domains 13-22: ~0.40+ GB (~5.8-6.5%)
PLATEAU_MIX_GB: Dict[str, float] = {
    "02_code.txt": 0.70,
    "12_js_ts_clean.txt": 0.25,
    "03_stackexchange.txt": 0.50,
    "10_math_high_density.txt": 0.95,
    "04_math_stem.txt": 0.65,
    "01_web_edu.txt": 0.95,
    "05_textbooks_oer.txt": 0.60,
    "06_wikipedia_2026.txt": 0.40,
    "07_papers.txt": 0.40,
    "09_everyday_howto.txt": 0.50,
    "11_commonsense_science_howto.txt": 0.40,
    "08_books.txt": 0.15,
    "13_llm_research.txt": 0.06,
    "14_earth_space_science.txt": 0.31,
    "15_humanities_phil_religion.txt": 0.091,
    "16_systems_hw_net_crypto.txt": 0.070,
    "22_law_governance_urban.txt": 0.180,
    "25_sports.txt": 0.060,
}

PLATEAU_START_FRAC: Dict[str, float] = {
    "02_code.txt": 0.30,
    "12_js_ts_clean.txt": 0.35,
    "03_stackexchange.txt": 0.35,
    "10_math_high_density.txt": 0.45,
    "04_math_stem.txt": 0.42,
    "01_web_edu.txt": 0.40,
    "05_textbooks_oer.txt": 0.38,
    "06_wikipedia_2026.txt": 0.52,
    "07_papers.txt": 0.38,
    "09_everyday_howto.txt": 0.62,
    "11_commonsense_science_howto.txt": 0.45,
    "08_books.txt": 0.40,
    "13_llm_research.txt": 0.0,
    "14_earth_space_science.txt": 0.0,
    "15_humanities_phil_religion.txt": 0.0,
    "16_systems_hw_net_crypto.txt": 0.0,
    "22_law_governance_urban.txt": 0.0,
    "25_sports.txt": 0.0,
}

NEXT_PLATEAU_MIX_GB: Dict[str, float] = {
    "01_web_edu.txt": 0.95,
    "02_code.txt": 0.90,
    "03_stackexchange.txt": 0.55,
    "04_math_stem.txt": 0.38,
    "05_textbooks_oer.txt": 0.50,
    "06_wikipedia_2026.txt": 0.40,
    "07_papers.txt": 0.32,
    "08_books.txt": 0.11,
    "09_everyday_howto.txt": 0.45,
    "10_math_high_density.txt": 0.85,
    "11_commonsense_science_howto.txt": 0.35,
    "12_js_ts_clean.txt": 0.25,
    "13_llm_research.txt": 0.06,
    "14_earth_space_science.txt": 0.26,
    "15_humanities_phil_religion.txt": 0.04,
    "16_systems_hw_net_crypto.txt": 0.07,
    "22_law_governance_urban.txt": 0.10,
    "23_medicine_biomed.txt": 0.15,
    "24_econ_finance_stem.txt": 0.16,
    "25_sports.txt": 0.02,
}

NEXT_PLATEAU_START_FRAC: Dict[str, float] = {
    "01_web_edu.txt": 0.56,
    "02_code.txt": 0.46,
    "03_stackexchange.txt": 0.53,
    "04_math_stem.txt": 0.84,
    "05_textbooks_oer.txt": 0.65,
    "06_wikipedia_2026.txt": 0.73,
    "07_papers.txt": 0.58,
    "08_books.txt": 0.74,
    "09_everyday_howto.txt": 0.79,
    "10_math_high_density.txt": 0.0,
    "11_commonsense_science_howto.txt": 0.0,
    "12_js_ts_clean.txt": 0.0,
    "13_llm_research.txt": 0.0,
    "14_earth_space_science.txt": 0.0,
    "15_humanities_phil_religion.txt": 0.0,
    "16_systems_hw_net_crypto.txt": 0.0,
    "22_law_governance_urban.txt": 0.0,
    "23_medicine_biomed.txt": 0.0,
    "24_econ_finance_stem.txt": 0.0,
    "25_sports.txt": 0.0,
}

ANNEAL_MIX_GB: Dict[str, float] = {
    "05_textbooks_oer.txt": 0.45,
    "06_wikipedia_2026.txt": 0.35,
    "10_math_high_density.txt": 0.50,
    "04_math_stem.txt": 0.25,
    "01_web_edu.txt": 0.35,
    "11_commonsense_science_howto.txt": 0.20,
    "02_code.txt": 0.35,
    "12_js_ts_clean.txt": 0.12,
    "07_papers.txt": 0.15,
    "03_stackexchange.txt": 0.22,
    "13_llm_research.txt": 0.04,
    "14_earth_space_science.txt": 0.16,
    "15_humanities_phil_religion.txt": 0.108,
    "16_systems_hw_net_crypto.txt": 0.070,
    "22_law_governance_urban.txt": 0.26,
    "23_medicine_biomed.txt": 0.10,
    "24_econ_finance_stem.txt": 0.10,
    "25_sports.txt": 0.08,
}

ANNEAL_START_FRAC: Dict[str, float] = {
    k: (0.0 if (k[:2].isdigit() and int(k[:2]) >= 13) else 0.74)
    for k in ANNEAL_MIX_GB
}

NEXT_ANNEAL_MIX_GB: Dict[str, float] = {
    "01_web_edu.txt": 0.35,
    "02_code.txt": 0.35,
    "03_stackexchange.txt": 0.22,
    "04_math_stem.txt": 0.25,
    "05_textbooks_oer.txt": 0.45,
    "06_wikipedia_2026.txt": 0.35,
    "07_papers.txt": 0.15,
    "08_books.txt": 0.08,
    "09_everyday_howto.txt": 0.18,
    "10_math_high_density.txt": 0.50,
    "11_commonsense_science_howto.txt": 0.20,
    "12_js_ts_clean.txt": 0.12,
    "13_llm_research.txt": 0.04,
    "14_earth_space_science.txt": 0.16,
    "15_humanities_phil_religion.txt": 0.06,
    "16_systems_hw_net_crypto.txt": 0.07,
    "22_law_governance_urban.txt": 0.16,
    "23_medicine_biomed.txt": 0.12,
    "24_econ_finance_stem.txt": 0.12,
    "25_sports.txt": 0.06,
}

NEXT_ANNEAL_START_FRAC: Dict[str, float] = {
    k: (0.0 if (k[:2].isdigit() and int(k[:2]) >= 13) else 0.78)
    for k in NEXT_ANNEAL_MIX_GB
}

# Knowledge + reasoning tilted, forum-scrubbed mix (~6.8 GB raw -> ~1.9B tokens).
CLEAN_PLATEAU_MIX_GB: Dict[str, float] = {
    "01_web_edu.txt": 0.90,
    "02_code.txt": 0.90,
    "03_stackexchange.txt": 0.38,
    "04_math_stem.txt": 0.65,
    "05_textbooks_oer.txt": 0.75,
    "06_wikipedia_2026.txt": 0.65,
    "07_papers.txt": 0.45,
    "08_books.txt": 0.15,
    "09_everyday_howto.txt": 0.35,
    "10_math_high_density.txt": 0.85,
    "11_commonsense_science_howto.txt": 0.28,
    "12_js_ts_clean.txt": 0.25,
    "13_llm_research.txt": 0.057,
    "14_earth_space_science.txt": 0.252,
    "15_humanities_phil_religion.txt": 0.035,
    "16_systems_hw_net_crypto.txt": 0.067,
    "22_law_governance_urban.txt": 0.090,
    "23_medicine_biomed.txt": 0.146,
    "24_econ_finance_stem.txt": 0.157,
    "25_sports.txt": 0.014,
}

CLEAN_PLATEAU_START_FRAC: Dict[str, float] = {
    "01_web_edu.txt": 0.84,
    "02_code.txt": 0.66,
    "03_stackexchange.txt": 0.86,
    "04_math_stem.txt": 0.15,
    "05_textbooks_oer.txt": 0.05,
    "06_wikipedia_2026.txt": 0.10,
    "07_papers.txt": 0.74,
    "08_books.txt": 0.05,
    "09_everyday_howto.txt": 0.25,
    "10_math_high_density.txt": 0.50,
    "11_commonsense_science_howto.txt": 0.55,
    "12_js_ts_clean.txt": 0.35,
    "13_llm_research.txt": 0.0,
    "14_earth_space_science.txt": 0.0,
    "15_humanities_phil_religion.txt": 0.0,
    "16_systems_hw_net_crypto.txt": 0.0,
    "22_law_governance_urban.txt": 0.0,
    "23_medicine_biomed.txt": 0.0,
    "24_econ_finance_stem.txt": 0.0,
    "25_sports.txt": 0.0,
}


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


def build_siltok(
    mode: str,
    n_windows: int = 200,
    audit_only: bool = False,
    out_override: str = "",
    manifest_override: str = "",
) -> int:
    t0 = time.time()
    val_grams = P.build_val_16grams(step=4)

    if mode == "plateau":
        mix_cfg = PLATEAU_MIX_GB
        start_cfg = PLATEAU_START_FRAC
        out_siltok = PLATEAU_OUT_SILTOK
        out_manifest = PLATEAU_OUT_MANIFEST
        sft_path: Optional[Path] = None
        sft_target_frac = 0.0
        seed = 20261401
        resume_from = "/mnt/f/shale-data/models/shale_moe15b_v7_s2.silckpt"
        scrub_forum = False
    elif mode == "plateau_next":
        mix_cfg = NEXT_PLATEAU_MIX_GB
        start_cfg = NEXT_PLATEAU_START_FRAC
        out_siltok = NEXT_PLATEAU_OUT_SILTOK
        out_manifest = NEXT_PLATEAU_OUT_MANIFEST
        sft_path = None
        sft_target_frac = 0.0
        seed = 20261501
        resume_from = "/mnt/f/shale-data/models/shale_moe15b_v7_w14_p1.silckpt"
        scrub_forum = False
    elif mode == "plateau_clean":
        mix_cfg = CLEAN_PLATEAU_MIX_GB
        start_cfg = CLEAN_PLATEAU_START_FRAC
        out_siltok = CLEAN_PLATEAU_OUT_SILTOK
        out_manifest = CLEAN_PLATEAU_OUT_MANIFEST
        sft_path = None
        sft_target_frac = 0.0
        seed = 20261601
        resume_from = "/mnt/f/shale-data/models/shale_moe15b_v7_w15_p1.silckpt"
        scrub_forum = True
    elif mode == "anneal":
        mix_cfg = ANNEAL_MIX_GB
        start_cfg = ANNEAL_START_FRAC
        out_siltok = ANNEAL_OUT_SILTOK
        out_manifest = ANNEAL_OUT_MANIFEST
        sft_path = SFT_V5_PATH
        sft_target_frac = 0.07
        seed = 20261403
        resume_from = ""
        scrub_forum = False
    elif mode == "anneal_next":
        mix_cfg = NEXT_ANNEAL_MIX_GB
        start_cfg = NEXT_ANNEAL_START_FRAC
        out_siltok = NEXT_ANNEAL_OUT_SILTOK
        out_manifest = NEXT_ANNEAL_OUT_MANIFEST
        sft_path = SFT_V8_PATH
        sft_target_frac = 0.07
        seed = 20261503
        resume_from = ""
        scrub_forum = True
    else:
        raise ValueError(f"Unsupported mode: {mode}")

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

    if mode in ("plateau", "plateau_next", "plateau_clean"):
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
        out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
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
        choices=("plateau", "plateau_next", "plateau_clean", "anneal", "anneal_next"),
        default="anneal",
        help="Shard recipe to build: 'plateau', 'plateau_next', 'plateau_clean' (forum-scrubbed, knowledge/reasoning tilted), 'anneal', or 'anneal_next'.",
    )
    ap.add_argument("--out", default="", help="Optional output .siltok path override.")
    ap.add_argument("--manifest", default="", help="Optional output manifest JSON path override.")
    ap.add_argument("--audit-windows", type=int, default=200, help="Number of random 256-token overlap checks.")
    ap.add_argument("--audit-only", action="store_true", help="Run pre-flight audit & write manifest on an existing .siltok shard.")
    args = ap.parse_args()
    return build_siltok(args.mode, n_windows=args.audit_windows, audit_only=args.audit_only, out_override=args.out, manifest_override=args.manifest)


if __name__ == "__main__":
    raise SystemExit(main())
