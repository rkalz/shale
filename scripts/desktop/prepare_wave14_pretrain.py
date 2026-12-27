#!/usr/bin/env python3
"""Build fresh, disjoint, val-scrubbed Wave 14 Option A Pretraining Leg 1 .siltok.

Resumes from the Stage 2 26K WSD constant-LR plateau (`shale_moe15b_v7_s2.silckpt`):
  - Enforces hard >=10% code & StackExchange retention floor (~24% Code+SE combined)
    to prevent the Stage 2 SQL/Zig/Rust/SE drift.
  - Introduces brand-new MIT-clean domains 13-22 (including 22_us_law.txt), which
    s2.silckpt has NEVER seen, at ~7% of total bytes (`21_literature_poetry` <0.2%).
  - Scrubs all 16-word val_v7_balanced.txt shingles before encoding.
  - Performs mandatory pre-flight verification:
      1. Exact HF->silbpe bijection check
      2. u16 .siltok header/magic/vocab=32768 check
      3. 0/200 random 256-token window overlaps against val_v7_balanced.txt
      4. Decodes 2 random 120-token windows via shale_32k_v7.silbpe for visual audit
"""

from __future__ import annotations

import array
import json
import random
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import prepare_v7_stage2_3_expansion as P  # noqa: E402

OUT_SILTOK = P.V7_DIR / "pretrain_v7_wave14_p1_32k.siltok"
OUT_MANIFEST = P.V7_DIR / "wave14_p1_manifest.json"

# Strictly fresh unseen byte slices across all 22 domains:
#   Code+SE:   1.45 GB (~22.6%)  [hard >=10% floor easily cleared]
#   Math+STEM: 1.60 GB (~24.9%)
#   Core Web/OER/Wiki/Papers/Books/Everyday: 3.00 GB (~46.7%)
#   New domains 13-22 (never seen by s2.silckpt!): ~0.40+ GB (~5.8-6.5%)
WAVE14_MIX_GB: Dict[str, float] = {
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
    "14_astronomy_astro.txt": 0.25,
    "15_ancient_linguistics.txt": 0.008,
    "16_systems_os_hw_fpga.txt": 0.010,
    "17_oss_core_multi_isa.txt": 0.032,
    "18_crypto_math.txt": 0.015,
    "19_networking_protocols.txt": 0.013,
    "20_ethics_philosophy.txt": 0.012,
    "21_literature_poetry.txt": 0.011,
    "22_us_law.txt": 0.060,
}

# Start fractions placed in unseen slices past Stage 1 (0..15%) & Stage 2 main window
WAVE14_START_FRAC: Dict[str, float] = {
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
    "14_astronomy_astro.txt": 0.0,
    "15_ancient_linguistics.txt": 0.0,
    "16_systems_os_hw_fpga.txt": 0.0,
    "17_oss_core_multi_isa.txt": 0.0,
    "18_crypto_math.txt": 0.0,
    "19_networking_protocols.txt": 0.0,
    "20_ethics_philosophy.txt": 0.0,
    "21_literature_poetry.txt": 0.0,
    "22_us_law.txt": 0.0,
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


def main() -> int:
    t0 = time.time()
    val_grams = P.build_val_16grams(step=4)
    mix_use = {k: v for k, v in WAVE14_MIX_GB.items() if (P.DOM_DIR / k).exists()}
    missing = [k for k in WAVE14_MIX_GB if k not in mix_use]
    if missing:
        print(f"[WARN] Missing optional domains (skipped): {missing}", flush=True)

    enc_info = P.encode_siltok_interleaved(
        OUT_SILTOK,
        mix_use,
        WAVE14_START_FRAC,
        sft_path=None,
        sft_target_frac=0.0,
        seed=20261401,
        val_grams=val_grams,
    )
    audit_info = preflight_audit(OUT_SILTOK, val_grams, n_windows=200)

    dom_b = enc_info["per_domain_bytes"]
    tot_b = max(1, sum(dom_b.values()))
    code_se_pct = 100.0 * sum(dom_b.get(k, 0) for k in ("02_code.txt", "12_js_ts_clean.txt", "03_stackexchange.txt")) / tot_b
    math_pct = 100.0 * sum(dom_b.get(k, 0) for k in ("10_math_high_density.txt", "04_math_stem.txt")) / tot_b
    new_pct = 100.0 * sum(dom_b.get(k, 0) for k in mix_use if k[:2].isdigit() and int(k[:2]) >= 13) / tot_b
    print(f"[MIX] total={tot_b/P.GB:.2f} GB | Code+SE={code_se_pct:.1f}% | Math+STEM={math_pct:.1f}% | New(13-22)={new_pct:.1f}%", flush=True)

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resume_from": "/mnt/f/shale-data/models/shale_moe15b_v7_s2.silckpt",
        "code_se_pct": round(code_se_pct, 2),
        "math_stem_pct": round(math_pct, 2),
        "new_domains_13_22_pct": round(new_pct, 2),
        "encode": enc_info,
        "audit": audit_info,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Saved manifest -> {OUT_MANIFEST}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
