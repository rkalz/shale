#!/usr/bin/env python3
"""Pre-build Wave 14 high-density annealing/cooldown .siltok (`~0.85B` tokens + 7% SFT v5).

Uses strictly disjoint tail slices (`0.74`) on core domains 01-12 and full fresh
domains 13-22 (including the expanded 35.63 MB `22_us_law.txt` with 4,500 Harvard
COLD Cases judicial opinions). Scrubs all 16-word val_v7_balanced.txt shingles via
Speedup 1's parallel forked scrubber and runs the 200-window pre-flight audit.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import prepare_v7_stage2_3_expansion as P  # noqa: E402
import prepare_wave14_pretrain as W14  # noqa: E402

OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave14_anneal_32k.siltok"
OUT_MANIFEST = P.V7_DIR / "wave14_anneal_manifest.json"
SFT_V5_PATH = P.SFT_DIR / "sft_v7_balanced_v5.txt"

WAVE14_ANNEAL_MIX_GB: Dict[str, float] = {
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
    "14_astronomy_astro.txt": 0.08,
    "15_ancient_linguistics.txt": 0.008,
    "16_systems_os_hw_fpga.txt": 0.010,
    "17_oss_core_multi_isa.txt": 0.032,
    "18_crypto_math.txt": 0.015,
    "19_networking_protocols.txt": 0.013,
    "20_ethics_philosophy.txt": 0.012,
    "21_literature_poetry.txt": 0.008,
    "22_us_law.txt": 0.040,
}

WAVE14_ANNEAL_START_FRAC: Dict[str, float] = {
    k: (0.0 if (k[:2].isdigit() and int(k[:2]) >= 13) else 0.74)
    for k in WAVE14_ANNEAL_MIX_GB
}


def main() -> int:
    t0 = time.time()
    val_grams = P.build_val_16grams(step=4)
    mix_use = {k: v for k, v in WAVE14_ANNEAL_MIX_GB.items() if (P.DOM_DIR / k).exists()}
    missing = [k for k in WAVE14_ANNEAL_MIX_GB if k not in mix_use]
    if missing:
        print(f"[WARN] Missing optional domains (skipped): {missing}", flush=True)

    enc_info = P.encode_siltok_interleaved(
        OUT_SILTOK,
        mix_use,
        WAVE14_ANNEAL_START_FRAC,
        sft_path=SFT_V5_PATH,
        sft_target_frac=0.07,
        seed=20261403,
        val_grams=val_grams,
    )
    audit_info = W14.preflight_audit(OUT_SILTOK, val_grams, n_windows=200)

    dom_b = enc_info["per_domain_bytes"]
    tot_b = max(1, sum(dom_b.values()))
    code_se_pct = 100.0 * sum(dom_b.get(k, 0) for k in ("02_code.txt", "12_js_ts_clean.txt", "03_stackexchange.txt")) / tot_b
    math_pct = 100.0 * sum(dom_b.get(k, 0) for k in ("10_math_high_density.txt", "04_math_stem.txt")) / tot_b
    new_pct = 100.0 * sum(dom_b.get(k, 0) for k in mix_use if k[:2].isdigit() and int(k[:2]) >= 13) / tot_b
    sft_pct = 100.0 * dom_b.get("sft_v3", 0) / tot_b
    enc_tok_s = enc_info["tokens"] / max(1e-6, enc_info["elapsed_sec"])
    print(
        f"[ANNEAL-MIX] total={tot_b/P.GB:.2f} GB | Code+SE={code_se_pct:.1f}% | Math+STEM={math_pct:.1f}% | "
        f"New(13-22)={new_pct:.1f}% | SFT_v5={sft_pct:.1f}% | enc_speed={enc_tok_s/1e6:.2f}M tok/s",
        flush=True,
    )

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sft_blend": str(SFT_V5_PATH),
        "code_se_pct": round(code_se_pct, 2),
        "math_stem_pct": round(math_pct, 2),
        "new_domains_13_22_pct": round(new_pct, 2),
        "sft_v5_pct": round(sft_pct, 2),
        "encode_tok_per_sec": round(enc_tok_s, 1),
        "encode": enc_info,
        "audit": audit_info,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved manifest -> {OUT_MANIFEST}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
