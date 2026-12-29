#!/usr/bin/env python3
"""Build SFT v4 (normalized User:/Assistant: + ~5% honesty/abstention slice) and Shale-Honesty-24 probe.

Reads:
  - /mnt/f/shale-data/v7/sft/sft_v7_balanced_v3.txt
  - /mnt/f/shale-data/v7/orpo_v7.txt (extracts human SQuAD-v2-style unanswerable abstentions)
Writes:
  - /mnt/f/shale-data/evals/tier2/shale_honesty_24.jsonl (strictly disjoint 24-item probe)
  - /mnt/f/shale-data/v7/sft/sft_v7_balanced_v4.txt (100% User:/Assistant:, 0 internal \\n\\n, 0 leaks)
  - /mnt/f/shale-data/v7/sft/sft_v4_manifest.json
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_DESKTOP_DIR = str(Path(__file__).resolve().parent)
if _DESKTOP_DIR not in sys.path:
    sys.path.insert(0, _DESKTOP_DIR)
from _desktop_lib.honesty_probes import (  # noqa: E402, F401
    build_honesty_24,
    generate_honesty_sft_pairs,
)
SFT_V3 = Path("/mnt/f/shale-data/v7/sft/sft_v7_balanced_v3.txt")
ORPO_V7 = Path("/mnt/f/shale-data/v7/orpo_v7.txt")
OUT_SFT_V4 = Path("/mnt/f/shale-data/v7/sft/sft_v7_balanced_v4.txt")
OUT_MANIFEST = Path("/mnt/f/shale-data/v7/sft/sft_v4_manifest.json")
OUT_HONESTY = Path("/mnt/f/shale-data/evals/tier2/shale_honesty_24.jsonl")
EVAL_DIRS = [Path("/mnt/f/shale-data/evals"), Path("/mnt/f/shale-data/evals/tier2")]

_ABSTAIN_EXTRACT_RE = re.compile(
    r"(?:not in the provided context|not mentioned in the (?:provided )?context|"
    r"not (?:stated|provided|specified|given) in the (?:context|passage|text)|"
    r"cannot be answered|insufficient information|does not (?:mention|provide|specify|state|contain))",
    flags=re.IGNORECASE,
)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def word_shingles(s: str, k: int = 16) -> Set[str]:
    ws = norm_text(s).split()
    if len(ws) < k:
        return set()
    return {" ".join(ws[i : i + k]) for i in range(len(ws) - k + 1)}


def collapse_blank_lines(s: str) -> str:
    return re.sub(r"\n{2,}", "\n", s.replace("\r\n", "\n").replace("\r", "\n")).strip()


def extract_orpo_abstentions(max_n: int = 1200) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    if not ORPO_V7.exists():
        return out
    raw = ORPO_V7.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    for blk in raw.split("\n\n"):
        if "Chosen:" not in blk or "Rejected:" not in blk:
            continue
        c_idx = blk.find("Chosen:")
        r_idx = blk.find("Rejected:")
        if r_idx <= c_idx:
            continue
        prompt = collapse_blank_lines(blk[:c_idx])
        chosen = collapse_blank_lines(blk[c_idx + len("Chosen:") : r_idx])
        if not prompt or not chosen or len(chosen) < 20:
            continue
        if not _ABSTAIN_EXTRACT_RE.search(chosen):
            continue
        if not prompt.startswith("User:"):
            prompt = "User: " + prompt.lstrip()
        out.append((prompt, chosen))
        if len(out) >= max_n:
            break
    return out


def load_eval_leak_sets() -> Tuple[Set[str], Set[str]]:
    exact_prompts: Set[str] = set()
    shingles: Set[str] = set()
    for d in EVAL_DIRS:
        if not d.exists():
            continue
        for jp in sorted(d.glob("*.jsonl")):
            for line in jp.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                for key in ("question", "prompt", "problem"):
                    val = row.get(key)
                    if isinstance(val, str) and val.strip():
                        nt = norm_text(val)
                        if len(nt) >= 18:
                            exact_prompts.add(nt)
                        shingles.update(word_shingles(val, 16))
    return exact_prompts, shingles


def is_leaking(prompt: str, exact_prompts: Set[str], shingles: Set[str]) -> bool:
    clean = prompt[5:].strip() if prompt.startswith("User:") else prompt
    nt = norm_text(clean)
    if nt in exact_prompts:
        return True
    for sh in word_shingles(clean, 16):
        if sh in shingles:
            return True
    return False


def main() -> int:
    t0 = time.time()
    honesty_24 = build_honesty_24()
    OUT_HONESTY.parent.mkdir(parents=True, exist_ok=True)
    OUT_HONESTY.write_text("\n".join(json.dumps(x) for x in honesty_24) + "\n", encoding="utf-8")
    print(f"[HONESTY-24] Wrote {len(honesty_24)} items -> {OUT_HONESTY}")

    exact_prompts, eval_shingles = load_eval_leak_sets()
    print(f"[LEAK-INDEX] Loaded {len(exact_prompts)} exact prompts, {len(eval_shingles)} 16-word shingles")

    raw_v3 = SFT_V3.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    raw_blocks = [b.strip() for b in raw_v3.split("\n\n") if b.strip()]

    kept_blocks: List[str] = []
    seen_keys: Set[str] = set()
    prefixed_fixed = 0
    skipped_no_asst = 0
    skipped_empty = 0
    skipped_dup = 0
    leaks_dropped_v3 = 0

    for blk in raw_blocks:
        if "Assistant:" not in blk:
            skipped_no_asst += 1
            continue
        idx = blk.rfind("Assistant:")
        prompt = collapse_blank_lines(blk[:idx])
        resp = collapse_blank_lines(blk[idx + len("Assistant:") :])
        if not prompt or not resp:
            skipped_empty += 1
            continue
        if not prompt.startswith("User:"):
            prompt = "User: " + prompt
            prefixed_fixed += 1
        elif not prompt.startswith("User: "):
            prompt = "User: " + prompt[5:].lstrip()
            prefixed_fixed += 1
        if is_leaking(prompt, exact_prompts, eval_shingles):
            leaks_dropped_v3 += 1
            continue
        full = f"{prompt}\nAssistant: {resp}"
        key = norm_text(full)[:180]
        if key in seen_keys:
            skipped_dup += 1
            continue
        seen_keys.add(key)
        kept_blocks.append(full)

    print(
        f"[SFT-V3-NORM] raw={len(raw_blocks)} kept={len(kept_blocks)} "
        f"prefixed_fixed={prefixed_fixed} skipped_no_asst={skipped_no_asst} "
        f"skipped_empty={skipped_empty} skipped_dup={skipped_dup} leaks_dropped={leaks_dropped_v3}"
    )

    # Extract ORPO human abstentions
    orpo_abs = extract_orpo_abstentions(max_n=1200)
    added_orpo_abs = 0
    leaks_dropped_orpo = 0
    for prompt, resp in orpo_abs:
        if is_leaking(prompt, exact_prompts, eval_shingles):
            leaks_dropped_orpo += 1
            continue
        full = f"{prompt}\nAssistant: {resp}"
        key = norm_text(full)[:180]
        if key in seen_keys:
            continue
        seen_keys.add(key)
        kept_blocks.append(full)
        added_orpo_abs += 1

    # Add deterministic honesty/abstention pairs
    gen_abs = generate_honesty_sft_pairs()
    added_gen_abs = 0
    leaks_dropped_gen = 0
    for _kind, prompt, resp in gen_abs:
        if is_leaking(prompt, exact_prompts, eval_shingles):
            leaks_dropped_gen += 1
            continue
        full = f"{prompt}\nAssistant: {resp}"
        key = norm_text(full)[:180]
        if key in seen_keys:
            continue
        seen_keys.add(key)
        kept_blocks.append(full)
        added_gen_abs += 1

    rng = random.Random(20261226)
    rng.shuffle(kept_blocks)

    # Post-verification assertions: 100% User:, 0 internal \n\n, 0 leaks
    bad_prefix = 0
    bad_internal_nn = 0
    bad_asst = 0
    remaining_leaks = 0
    for blk in kept_blocks:
        if not blk.startswith("User: "):
            bad_prefix += 1
        if "\n\n" in blk:
            bad_internal_nn += 1
        if "\nAssistant: " not in blk:
            bad_asst += 1
        p = blk.rsplit("\nAssistant: ", 1)[0]
        if is_leaking(p, exact_prompts, eval_shingles):
            remaining_leaks += 1

    assert bad_prefix == 0, f"bad_prefix={bad_prefix}"
    assert bad_internal_nn == 0, f"bad_internal_nn={bad_internal_nn}"
    assert bad_asst == 0, f"bad_asst={bad_asst}"
    assert remaining_leaks == 0, f"remaining_leaks={remaining_leaks}"

    OUT_SFT_V4.write_text("\n\n".join(kept_blocks) + "\n\n", encoding="utf-8")
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sft_v4_path": str(OUT_SFT_V4),
        "sft_v4_bytes": OUT_SFT_V4.stat().st_size,
        "sft_v4_pairs": len(kept_blocks),
        "sft_v3_raw_blocks": len(raw_blocks),
        "prefixed_user_fixed": prefixed_fixed,
        "skipped_no_asst": skipped_no_asst,
        "skipped_empty": skipped_empty,
        "skipped_dup": skipped_dup,
        "leaks_dropped_v3": leaks_dropped_v3,
        "orpo_abstentions_found": len(orpo_abs),
        "orpo_abstentions_added": added_orpo_abs,
        "leaks_dropped_orpo": leaks_dropped_orpo,
        "generated_honesty_added": added_gen_abs,
        "leaks_dropped_gen": leaks_dropped_gen,
        "honesty_total_added": added_orpo_abs + added_gen_abs,
        "honesty_frac": round((added_orpo_abs + added_gen_abs) / max(1, len(kept_blocks)), 4),
        "remaining_leaks": remaining_leaks,
        "bad_prefix": bad_prefix,
        "bad_internal_nn": bad_internal_nn,
        "honesty_probe_path": str(OUT_HONESTY),
        "honesty_probe_items": len(honesty_24),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
