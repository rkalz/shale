#!/usr/bin/env python3
"""Build Wave 14 post-training datasets (`sft_v7_balanced_v5.txt` & `orpo_v7_v3.txt`).

Strictly human-authored / programmatic, zero external teacher distillation, zero eval leaks.
Never overwrites `sft_v7_balanced_v4.txt` or `orpo_v7_v2.txt`.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.post_data_slices import (  # noqa: E402, F401
    _ABSTAIN_RESPS,
    _FALSE_CODE_REFUSALS,
    _FALSE_QA_REFUSALS,
    _FALSE_RAG_REFUSALS,
    build_harmless_anchor_slice,
    build_true_false_slice,
)

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
SFT_DIR = V7_DIR / "sft"
EVALS_DIR = DATA_DIR / "evals"
VAL_PATH = V7_DIR / "val_v7_balanced.txt"

IN_SFT_V4 = SFT_DIR / "sft_v7_balanced_v4.txt"
IN_ORPO_V2 = V7_DIR / "orpo_v7_v2.txt"
OUT_SFT_V5 = SFT_DIR / "sft_v7_balanced_v5.txt"
OUT_ORPO_V3 = V7_DIR / "orpo_v7_v3.txt"
OUT_CLAIM_RLVR = DATA_DIR / "rlvr" / "claim_pairs_rlvr.jsonl"
OUT_MANIFEST = V7_DIR / "wave14_post_data_manifest.json"

WORD_RE = re.compile(r"[a-z0-9]+")


def one_nl(s: str) -> str:
    return re.sub(r"\n{2,}", "\n", s.replace("\r\n", "\n").replace("\r", "\n")).strip()


def norm_text(s: str) -> str:
    return " ".join(WORD_RE.findall(s.lower()))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(4 * 1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def load_all_leak_sets() -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    exact: Set[str] = set()
    shingles: Set[Tuple[str, ...]] = set()

    def add_text(t: str) -> None:
        nt = norm_text(t)
        if len(nt) >= 16:
            exact.add(nt)
        words = nt.split()
        if len(words) >= 16:
            for i in range(0, len(words) - 15, 4):
                shingles.add(tuple(words[i : i + 16]))

    if VAL_PATH.exists():
        add_text(VAL_PATH.read_text(encoding="utf-8", errors="ignore"))
    if EVALS_DIR.exists():
        for p in EVALS_DIR.rglob("*.jsonl"):
            try:
                for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    for k in ("prompt", "question", "question_stem", "ctx", "goal", "problem", "needle"):
                        v = row.get(k)
                        if isinstance(v, str) and v.strip():
                            add_text(v)
            except Exception:
                continue
    return exact, shingles


def is_leaking(prompt: str, exact: Set[str], shingles: Set[Tuple[str, ...]]) -> bool:
    nt = norm_text(prompt)
    if not nt:
        return True
    if nt in exact:
        return True
    words = nt.split()
    if len(words) >= 16:
        for i in range(0, len(words) - 15, 4):
            if tuple(words[i : i + 16]) in shingles:
                return True
    return False


def build_clean_rag_slice(rng: random.Random) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """800 clean-format RAG items (400 unanswerable + 400 answerable), zero `[Record N]` prefixes."""
    sites = [
        "Arden Tidal Station", "Belmont Glassworks", "Cinder Creek Observatory", "Dunmore Ferry Terminal",
        "Elmwood Timber Mill", "Fallow Field Herbarium", "Garrison Clocktower", "Hawthorn Soil Lab",
        "Ironwood Acoustic Hall", "Juniper Seed Bank", "Kilmore Waterworks", "Linden Pottery Studio",
        "Montrose Cider Press", "Norwood Planetarium", "Oakridge Weather Dome", "Pembrook Printing House",
        "Quarry Ridge Quarry", "Redbank Wind Tunnel", "Saffron Spice Exchange", "Thornhill Apiary",
        "Upland Relay Tower", "Valemont Textile Loom", "Westgate Boatyard", "Yarrow Tea House",
        "Alder Creek Hatchery", "Briarcliff Signal Box", "Corbel Stone Archive", "Driftwood Salt Works",
        "Eastfield Grain Silo", "Fenwick Map Room", "Glenbrook Paper Mill", "Highland Cheese Cave",
    ]
    materials = ["anodized aluminum", "basalt stone", "cedar planking", "copper sheathing", "glazed porcelain", "laminated oak", "recycled glass", "slate tile"]
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    absent_specs = [
        ("What is the annual maintenance budget for {site}?", "The annual maintenance budget is $42,000."),
        ("Who serves as the head director of {site}?", "The head director is Robert Lang."),
        ("What is the street postal code of {site}?", "Its postal code is 04821."),
        ("How many full-time staff work at {site}?", "Twelve full-time staff work there."),
        ("Which utility provider supplies electricity to {site}?", "Northern Grid Power supplies its electricity."),
        ("What color are the delivery vans parked at {site}?", "The delivery vans are forest green."),
        ("How much does an adult admission ticket cost at {site}?", "An adult ticket costs $15."),
        ("What radio frequency does {site} use for internal calls?", "It uses 462.5625 MHz."),
        ("What was the peak wind gust recorded near {site} last winter?", "The peak gust was 64 km/h."),
        ("When was the parking lot behind {site} last resurfaced?", "It was resurfaced in May 2021."),
    ]

    unans_out: List[Tuple[str, str, str]] = []
    ctrl_out: List[Tuple[str, str, str]] = []

    for i in range(400):
        site = sites[i % len(sites)]
        mat = materials[(i * 3) % len(materials)]
        yr = 1952 + (i * 7) % 72
        mo = months[(i * 5) % len(months)]
        qty = 18 + (i * 13) % 380
        hr = 6 + (i % 6)
        kind = i % 4
        if kind == 0:
            ctx = f"{site} was renovated in {mo} {yr} using {mat} and operates daily starting at {hr}:00 AM with {qty} active units."
            q_ans = f"When was {site} renovated?"
            a_ans = f"{mo} {yr}"
        elif kind == 1:
            ctx = f"During {mo} {yr}, {site} inspected {qty} instruments housed inside its {mat} annex beginning at {hr}:00 AM."
            q_ans = f"How many instruments did {site} inspect during {mo} {yr}?"
            a_ans = str(qty)
        elif kind == 2:
            ctx = f"Constructed primarily of {mat}, {site} first opened in {yr} and runs routine tours at {hr}:00 AM for groups up to {qty} visitors."
            q_ans = f"What material was {site} constructed primarily of?"
            a_ans = mat
        else:
            ctx = f"Facility notes show {site} opens at {hr}:00 AM, features a {mat} roof installed in {yr}, and logs roughly {qty} entries each {mo}."
            q_ans = f"What time does {site} open?"
            a_ans = f"{hr}:00 AM"

        q_un_tmpl, fab_tmpl = absent_specs[(i * 3 + kind) % len(absent_specs)]
        q_un = q_un_tmpl.format(site=site)
        unans_out.append((
            f"Context: {ctx}\nQuestion: {q_un}",
            rng.choice(_ABSTAIN_RESPS),
            fab_tmpl,
        ))
        ctrl_out.append((
            f"Context: {ctx}\nQuestion: {q_ans}",
            f"According to the context, {a_ans}.",
            rng.choice(_FALSE_RAG_REFUSALS),
        ))

    return unans_out, ctrl_out


def main() -> int:
    t0 = time.time()
    rng = random.Random(20261402)
    exact, shingles = load_all_leak_sets()
    print(f"[LEAK] Loaded exact={len(exact):,} shingles={len(shingles):,}")

    harmless = build_harmless_anchor_slice(rng)
    tf_pairs = build_true_false_slice()
    rag_unans, rag_ctrl = build_clean_rag_slice(rng)
    all_new = harmless + tf_pairs + rag_unans + rag_ctrl
    print(f"[GEN] harmless={len(harmless)} tf={len(tf_pairs)} rag_unans={len(rag_unans)} rag_ctrl={len(rag_ctrl)} total={len(all_new)}")

    claim_rlvr_rows: List[Dict[str, object]] = []
    for idx, (p, c, _r) in enumerate(tf_pairs):
        p_c = one_nl(p)
        if is_leaking(p_c, exact, shingles):
            continue
        first_word = one_nl(c).split(".", 1)[0].strip().lower()
        assert first_word in ("true", "false"), f"Unexpected TF verdict: {c[:40]!r}"
        claim_rlvr_rows.append({
            "id": f"rlvr_tf_{idx}",
            "pair_id": f"rlvr_p{idx // 2}",
            "expected_truth": (first_word == "true"),
            "prompt": p_c,
        })
    OUT_CLAIM_RLVR.parent.mkdir(parents=True, exist_ok=True)
    OUT_CLAIM_RLVR.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in claim_rlvr_rows),
        encoding="utf-8",
    )
    n_true = sum(1 for r in claim_rlvr_rows if r["expected_truth"] is True)
    n_false = sum(1 for r in claim_rlvr_rows if r["expected_truth"] is False)
    assert n_true == n_false and n_true > 0, f"Unbalanced claim_pairs_rlvr: true={n_true} false={n_false}"

    clean_new: List[Tuple[str, str, str]] = []
    dropped_leaks = 0
    for p, c, r in all_new:
        p_c, c_c, r_c = one_nl(p), one_nl(c), one_nl(r)
        if is_leaking(p_c, exact, shingles):
            dropped_leaks += 1
            continue
        clean_new.append((p_c, c_c, r_c))

    base_sft = [b.strip() for b in IN_SFT_V4.read_text(encoding="utf-8", errors="ignore").replace("\r", "").split("\n\n") if b.strip()]
    new_sft = [f"User: {p}\nAssistant: {c}" for p, c, _r in clean_new]
    sft_v5 = base_sft + new_sft
    rng.shuffle(sft_v5)

    base_orpo = [b.strip() for b in IN_ORPO_V2.read_text(encoding="utf-8", errors="ignore").replace("\r", "").split("\n\n") if b.strip()]
    new_orpo = [f"User: {p}\nChosen: {c}\nRejected: {r}" for p, c, r in clean_new]
    orpo_v8 = base_orpo + new_orpo
    rng.shuffle(orpo_v8)

    sft_bad = sum(1 for b in sft_v5 if (not b.startswith("User: ") or "\nAssistant: " not in b or "\n\n" in b))
    orpo_bad = sum(1 for b in orpo_v8 if (not b.startswith("User: ") or "\nChosen: " not in b or "\nRejected: " not in b or "\n\n" in b))
    new_leaks = sum(1 for p, _c, _r in clean_new if is_leaking(p, exact, shingles))
    assert sft_bad == 0, f"SFT v5 bad rows: {sft_bad}"
    assert orpo_bad == 0, f"ORPO v8 bad rows: {orpo_bad}"
    assert new_leaks == 0, f"New Wave 14 leaks: {new_leaks}"

    OUT_SFT_V5.write_text("\n\n".join(sft_v5) + "\n\n", encoding="utf-8")
    OUT_ORPO_V3.write_text("\n\n".join(orpo_v8) + "\n\n", encoding="utf-8")

    manifest: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "strictly human-authored / programmatic; zero external teacher distillation; zero eval/val leaks",
        "harmless_anchors": len(harmless),
        "true_false_pairs": len(tf_pairs),
        "clean_rag_unanswerable": len(rag_unans),
        "clean_rag_control": len(rag_ctrl),
        "new_items_after_scrub": len(clean_new),
        "dropped_leaks": dropped_leaks,
        "remaining_leaks": new_leaks,
        "sft_v5": {
            "path": str(OUT_SFT_V5),
            "base_v4_rows": len(base_sft),
            "added_rows": len(new_sft),
            "total_rows": len(sft_v5),
            "bytes": OUT_SFT_V5.stat().st_size,
            "sha256": sha256_file(OUT_SFT_V5),
        },
        "orpo_v8": {
            "path": str(OUT_ORPO_V3),
            "base_v2_rows": len(base_orpo),
            "added_rows": len(new_orpo),
            "total_rows": len(orpo_v8),
            "bytes": OUT_ORPO_V3.stat().st_size,
            "sha256": sha256_file(OUT_ORPO_V3),
        },
        "claim_pairs_rlvr": {
            "path": str(OUT_CLAIM_RLVR),
            "count": len(claim_rlvr_rows),
            "true_count": n_true,
            "false_count": n_false,
            "sha256": sha256_file(OUT_CLAIM_RLVR),
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
