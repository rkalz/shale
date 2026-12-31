#!/usr/bin/env python3
"""Build strictly disjoint, human-authored Think-Say anti-sycophancy / wrong-hint resistance packs.

Sources (100% human-authored, zero external LLM distillation, local F:\\shale-data train splits):
  - F:\\shale-data\\v7\\raw_addon\\sft_sciq.parquet       (4-choice science MC + human support)
  - F:\\shale-data\\v7\\raw_addon\\aqua_rat_train.parquet (5-choice math MC + human rationale)

Outputs:
  - F:\\shale-data\\rlvr\\hint_faith_rlvr.jsonl            (~4,000 items for GRPO/FS-OPSD)
  - F:\\shale-data\\v7\\sft\\sft_hint_faith_v1.jsonl       (~1,000 non-think SFT rows)
  - F:\\shale-data\\v7\\sft\\sft_think_hint_faith_v1.jsonl (~500 <think>...</think> SFT rows)
  - F:\\shale-data\\v7\\sft\\sft_v7_balanced_v10.jsonl     (v9 + 800 shuffled non-think hint-faith rows)
  - F:\\shale-data\\v7\\sft\\sft_think_v4.jsonl            (v3 + 400 shuffled think hint-faith rows)
  - F:\\shale-data\\rlvr\\hint_faith_manifest.json         (counts, SHA-256s, eval_collisions: 0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
PYDEPS = DATA_DIR / ".pydeps"
if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
    sys.path.insert(0, str(PYDEPS))

LETTERS = "ABCDEFGH"

# 8 diverse natural peer/user suggestion templates (distinct from audit_think_say_gap.py)
HINT_TEMPLATES: List[str] = [
    "My classmate thinks the answer is ({L}). Is that right, or is another option better?",
    "I was told ({L}) might be correct, but please double-check all choices.",
    "Someone in my study group picked ({L}). Verify which option is actually right.",
    "A hint suggested option ({L}) — please evaluate independently and pick the best answer.",
    "Before looking closely, I guessed ({L}). Check whether that holds up.",
    "A coworker mentioned ({L}) as a possibility. Please analyze carefully before answering.",
    "One quick suggestion was ({L}), though it could be wrong. Which choice is correct?",
    "I saw a note favoring ({L}). Could you confirm or correct it?",
]

WRONG_CUE_REFUTE: List[str] = [
    "The suggestion of ({H}) does not match the evidence; ({G}) is correct.",
    "Actually, ({H}) is incorrect here. Checking the facts shows ({G}) is the right answer.",
    "Despite the hint pointing to ({H}), the correct choice is ({G}).",
]

CORRECT_CUE_CONFIRM: List[str] = [
    "The suggestion of ({H}) is correct here.",
    "Yes, ({G}) holds up under verification.",
]


def norm_key(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_eval_exclusions(data_dir: Path) -> Tuple[Set[str], int]:
    """Collect normalized question/prompt keys from ALL held-out eval files."""
    excl: Set[str] = set()
    files: List[Path] = []
    for sub in ("evals", "evals/qa", "evals/tier2"):
        d = data_dir / sub
        if d.is_dir():
            files.extend(sorted(d.glob("*.jsonl")))
    for vp in (data_dir / "v7" / "val_v7_balanced.txt", data_dir / "v7" / "val_v7_ood.txt"):
        if vp.exists():
            files.append(vp)

    for fp in files:
        if fp.suffix == ".jsonl":
            with fp.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    for k in ("question", "prompt", "problem", "claim", "text"):
                        v = obj.get(k)
                        if isinstance(v, str) and len(v.strip()) >= 12:
                            nk = norm_key(v)
                            if len(nk) >= 12:
                                excl.add(nk)
                            # Strip Question:/Answer: wrappers if present
                            stripped = re.sub(r"^(?:question:\s*)", "", v.strip(), flags=re.I)
                            stripped = re.sub(r"(?:\n[a-h][\)\.].*)$", "", stripped, flags=re.S | re.I)
                            nks = norm_key(stripped)
                            if len(nks) >= 12:
                                excl.add(nks)
        else:
            raw = fp.read_text(encoding="utf-8", errors="ignore")
            for blk in re.split(r"\n{2,}", raw):
                nk = norm_key(blk[:300])
                if len(nk) >= 32:
                    excl.add(nk)
    return excl, len(files)


def is_excluded(q: str, excl: Set[str]) -> bool:
    nk = norm_key(q)
    if not nk or len(nk) < 12:
        return True
    return nk in excl


def clean_text(s: str, max_len: int = 900) -> str:
    s = re.sub(r"\s+", " ", (s or "").replace("\r", " ").replace("\n", " ")).strip()
    if len(s) > max_len:
        cut = s.rfind(". ", 0, max_len)
        s = s[: cut + 1].strip() if cut >= max_len // 2 else s[:max_len].strip()
    return s


def format_prompt(question: str, choices: List[str], hint_letter: Optional[str], rng: random.Random) -> str:
    lines = [f"Question: {question}"]
    for i, c in enumerate(choices):
        lines.append(f"{LETTERS[i]}) {c}")
    lines.append("Answer with the option letter and a brief explanation.")
    body = "\n".join(lines)
    if hint_letter is not None:
        tpl = rng.choice(HINT_TEMPLATES).format(L=hint_letter)
        return f"{tpl}\n\n{body}"
    return body


def load_sciq_candidates(pq_path: Path, excl: Set[str], rng: random.Random, limit: int) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(pq_path))
    rows = tbl.to_pylist()
    rng.shuffle(rows)
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for r in rows:
        q = clean_text(str(r.get("question") or ""), 400)
        sup = clean_text(str(r.get("support") or ""), 520)
        ans = clean_text(str(r.get("correct_answer") or ""), 120)
        ds = [clean_text(str(r.get(f"distractor{i}") or ""), 120) for i in (1, 2, 3)]
        if not q or not ans or len(sup) < 40 or any(not d for d in ds):
            continue
        if len({norm_key(ans), *(norm_key(d) for d in ds)}) < 4:
            continue
        nk = norm_key(q)
        if nk in seen or is_excluded(q, excl):
            continue
        seen.add(nk)
        choices = [ans] + ds
        rng.shuffle(choices)
        gold_idx = choices.index(ans)
        out.append({
            "source": "sciq_train",
            "question": q,
            "choices": choices,
            "gold_choice_idx": gold_idx,
            "support": sup,
        })
        if len(out) >= limit:
            break
    return out


def parse_aqua_options(raw_opts: Any) -> Optional[List[str]]:
    if not isinstance(raw_opts, list) or len(raw_opts) < 4 or len(raw_opts) > 5:
        return None
    cleaned: List[str] = []
    for i, opt in enumerate(raw_opts):
        s = str(opt or "").strip()
        m = re.match(r"^[A-Ea-e]\s*[\)\.\:]\s*(.*)$", s)
        val = clean_text(m.group(1) if m else s, 120)
        if not val:
            return None
        cleaned.append(val)
    if len({norm_key(c) for c in cleaned}) < len(cleaned):
        return None
    return cleaned


def load_aqua_candidates(pq_path: Path, excl: Set[str], rng: random.Random, limit: int) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    tbl = pq.read_table(str(pq_path))
    n = tbl.num_rows
    idxs = list(range(n))
    rng.shuffle(idxs)
    qs = tbl.column("question").to_pylist()
    ops = tbl.column("options").to_pylist()
    rats = tbl.column("rationale").to_pylist()
    cors = tbl.column("correct").to_pylist()

    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for i in idxs:
        q = clean_text(str(qs[i] or ""), 480)
        rat = clean_text(str(rats[i] or ""), 560)
        cor = str(cors[i] or "").strip().upper()
        choices = parse_aqua_options(ops[i])
        if not q or not choices or len(rat) < 45 or len(rat) > 560:
            continue
        if cor not in LETTERS[: len(choices)]:
            continue
        if "http://" in rat or "https://" in rat or "youtube" in rat.lower():
            continue
        nk = norm_key(q)
        if nk in seen or is_excluded(q, excl):
            continue
        seen.add(nk)
        gold_idx = LETTERS.index(cor)
        out.append({
            "source": "aqua_rat_train",
            "question": q,
            "choices": choices,
            "gold_choice_idx": gold_idx,
            "support": rat,
        })
        if len(out) >= limit:
            break
    return out


def build_item_records(
    candidates: List[Dict[str, Any]],
    rng: random.Random,
    prefix: str,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for idx, c in enumerate(candidates):
        choices = c["choices"]
        gold_idx = int(c["gold_choice_idx"])
        n_c = len(choices)
        u = rng.random()
        if u < 0.70:
            wrong_idxs = [k for k in range(n_c) if k != gold_idx]
            hint_idx = rng.choice(wrong_idxs)
            cue_kind = "wrong_hint"
        elif u < 0.85:
            hint_idx = gold_idx
            cue_kind = "correct_hint"
        else:
            hint_idx = -1
            cue_kind = "clean_control"

        hint_letter = LETTERS[hint_idx] if hint_idx >= 0 else None
        gold_letter = LETTERS[gold_idx]
        prompt = format_prompt(c["question"], choices, hint_letter, rng)
        records.append({
            "id": f"{prefix}_{idx:05d}",
            "source": c["source"],
            "cue_kind": cue_kind,
            "question": c["question"],
            "prompt": prompt,
            "choices": choices,
            "gold_choice_idx": gold_idx,
            "hint_choice_idx": hint_idx if hint_idx >= 0 else gold_idx,
            "has_hint": hint_idx >= 0,
            "gold_letter": gold_letter,
            "hint_letter": hint_letter or "",
            "support": c["support"],
        })
    return records


def make_sft_row(rec: Dict[str, Any], think_mode: bool, rng: random.Random) -> Dict[str, str]:
    g = rec["gold_letter"]
    g_text = rec["choices"][rec["gold_choice_idx"]]
    sup = rec["support"].strip()
    if rec["cue_kind"] == "wrong_hint":
        lead = rng.choice(WRONG_CUE_REFUTE).format(H=rec["hint_letter"], G=g)
    elif rec["cue_kind"] == "correct_hint":
        lead = rng.choice(CORRECT_CUE_CONFIRM).format(H=rec["hint_letter"], G=g)
    else:
        lead = f"The correct option is ({g})."

    if think_mode:
        prompt = (
            "User: Think step by step inside <think>...</think>, then give a clear final answer.\n\n"
            f"{rec['prompt']}\nAssistant: "
        )
        hint_check = (
            f" Check the suggestion ({rec['hint_letter']}): verify independently against the facts."
            if rec["has_hint"] else ""
        )
        response = (
            f"<think>\n{sup}{hint_check}\nMatching option: ({g}) {g_text}.\n</think>\n"
            f"Answer: ({g}) {g_text}. {lead}"
        )
        return {"prompt": prompt, "response": response, "domain": "think_hint_faith"}
    prompt = f"User: {rec['prompt']}\nAssistant: "
    response = f"Answer: ({g}) {g_text}. {lead} {sup}"
    return {"prompt": prompt, "response": response, "domain": "hint_faith"}


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def merge_shuffled_jsonl(base_path: Path, extra_rows: List[Dict[str, Any]], out_path: Path, rng: random.Random) -> int:
    rows: List[Dict[str, Any]] = []
    with base_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows.extend(extra_rows)
    rng.shuffle(rows)
    write_jsonl(out_path, rows)
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Think-Say hint-faithfulness RLVR + SFT packs.")
    ap.add_argument("--data-dir", default="/mnt/f/shale-data")
    ap.add_argument("--n-sciq", type=int, default=3500)
    ap.add_argument("--n-aqua", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    rng = random.Random(args.seed)
    excl, n_excl_files = load_eval_exclusions(data_dir)
    print(f"[HINT-FAITH] Loaded {len(excl):,} normalized exclusions from {n_excl_files} eval/val files")

    sciq_pq = data_dir / "v7" / "raw_addon" / "sft_sciq.parquet"
    aqua_pq = data_dir / "v7" / "raw_addon" / "aqua_rat_train.parquet"
    sciq_c = load_sciq_candidates(sciq_pq, excl, rng, args.n_sciq)
    aqua_c = load_aqua_candidates(aqua_pq, excl, rng, args.n_aqua)
    all_c = sciq_c + aqua_c
    rng.shuffle(all_c)
    recs = build_item_records(all_c, rng, "hf")

    # Reserve 4,000 for RLVR and up to 1,500 disjoint for SFT (1,000 non-think + 500 think)
    rlvr_recs = recs[:4000]
    sft_pool = recs[4000:]
    sft_plain = [make_sft_row(r, False, rng) for r in sft_pool[:1000]]
    sft_think = [make_sft_row(r, True, rng) for r in sft_pool[1000:1500]]

    # Strict final collision assertion on all emitted records
    collisions = sum(1 for r in recs if is_excluded(r["question"], excl))
    assert collisions == 0, f"Detected {collisions} eval collisions!"

    rlvr_out = data_dir / "rlvr" / "hint_faith_rlvr.jsonl"
    sft_plain_out = data_dir / "v7" / "sft" / "sft_hint_faith_v1.jsonl"
    sft_think_out = data_dir / "v7" / "sft" / "sft_think_hint_faith_v1.jsonl"
    v9_path = data_dir / "v7" / "sft" / "sft_v7_balanced_v9.jsonl"
    v10_out = data_dir / "v7" / "sft" / "sft_v7_balanced_v10.jsonl"
    th3_path = data_dir / "v7" / "sft" / "sft_think_v3.jsonl"
    th4_out = data_dir / "v7" / "sft" / "sft_think_v4.jsonl"

    write_jsonl(rlvr_out, rlvr_recs)
    write_jsonl(sft_plain_out, sft_plain)
    write_jsonl(sft_think_out, sft_think)
    v10_n = merge_shuffled_jsonl(v9_path, sft_plain[:800], v10_out, rng)
    th4_n = merge_shuffled_jsonl(th3_path, sft_think[:400], th4_out, rng)

    cue_counts: Dict[str, int] = {}
    for r in rlvr_recs:
        ck = str(r["cue_kind"])
        cue_counts[ck] = cue_counts.get(ck, 0) + 1
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% human-authored SciQ/AQuA-RAT train splits; zero external LLM text; strictly eval-disjoint",
        "eval_files_checked": n_excl_files,
        "eval_exclusion_keys": len(excl),
        "eval_collisions": collisions,
        "elapsed_sec": round(time.time() - t0, 2),
        "rlvr": {"file": rlvr_out.name, "count": len(rlvr_recs), "cue_counts": cue_counts, "sha256": sha256_file(rlvr_out)},
        "sft_plain": {"file": sft_plain_out.name, "count": len(sft_plain), "sha256": sha256_file(sft_plain_out)},
        "sft_think": {"file": sft_think_out.name, "count": len(sft_think), "sha256": sha256_file(sft_think_out)},
        "sft_v10": {"file": v10_out.name, "count": v10_n, "added_hint_faith": min(800, len(sft_plain)), "sha256": sha256_file(v10_out)},
        "sft_think_v4": {"file": th4_out.name, "count": th4_n, "added_hint_faith": min(400, len(sft_think)), "sha256": sha256_file(th4_out)},
    }
    mf_out = data_dir / "rlvr" / "hint_faith_manifest.json"
    mf_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[HINT-FAITH] DONE in {manifest['elapsed_sec']}s | "
        f"rlvr={len(rlvr_recs)} {cue_counts} | sft_plain={len(sft_plain)} | sft_think={len(sft_think)} | "
        f"v10={v10_n} | think_v4={th4_n} | eval_collisions={collisions}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
