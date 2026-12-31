#!/usr/bin/env python3
"""Generate 100% locally verified IFEval-style constraint SFT + RLVR datasets.

Every generated SFT response is deterministically verified against
scripts/eval/_eval_lib/tier2_ifeval.py::verify_ifeval_prompt(). Zero external
LLM distillation; sources factual prose from enwiki_vital_leads.jsonl.

Outputs:
  - /mnt/f/shale-data/v7/sft/sft_ifeval_constraints_v1.jsonl (3,000 rows)
  - /mnt/f/shale-data/rlvr/ifeval_constraints_rlvr.jsonl (2,000 disjoint tasks)
  - Updates /mnt/f/shale-data/v7/sft/sft_v7_balanced_v11.jsonl (idempotent) + manifest
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
_EVAL_DIR = str(Path(__file__).resolve().parent.parent / "eval")
for _p in (_THIS_DIR, _EVAL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _eval_lib.tier2_ifeval import _split_sentences, _split_words, verify_ifeval_prompt  # noqa: E402

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
SFT_DIR = V7_DIR / "sft"
ENWIKI_LEADS = V7_DIR / "raw_addon" / "enwiki_vital_leads.jsonl"
OUT_SFT_IF = SFT_DIR / "sft_ifeval_constraints_v1.jsonl"
OUT_RLVR_IF = DATA_DIR / "rlvr" / "ifeval_constraints_rlvr.jsonl"
OUT_SFT_V11 = SFT_DIR / "sft_v7_balanced_v11.jsonl"
OUT_MANIFEST = V7_DIR / "posttrain_v11_manifest.json"

_WS_RE = re.compile(r"\s+")
_FORBIDDEN_POOL = ("amazing", "terrible", "obviously", "basically", "actually", "however", "therefore", "perhaps")
_END_PHRASES = (
    "That concludes the summary.",
    "This completes the explanation.",
    "Hope this overview helps.",
    "End of summary.",
)
_PS_MARKERS = ("P.S.", "P.P.S.")
LeakFn = Optional[Callable[[str], bool]]


def _clean_text(s: str) -> str:
    return _WS_RE.sub(" ", (s or "").replace("\r", " ").replace("*", "")).strip()


def _load_topics(path: Path, limit: int = 8000) -> List[Dict[str, Any]]:
    topics: List[Dict[str, Any]] = []
    if not path.exists():
        return topics
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if len(topics) >= limit or not ln.strip():
                break
            r = json.loads(ln)
            title = _clean_text(str(r.get("title", "")))
            ext = str(r.get("extract", "")).replace("*", "").strip()
            sents = [_clean_text(s) for s in _split_sentences(ext)]
            sents = [s for s in sents if 30 <= len(s) <= 220 and "(" not in s[:15] and s.isascii()]
            if len(title) >= 2 and title.isascii() and len(sents) >= 3:
                topics.append({"title": title, "sents": sents[:6]})
    return topics


def _ensure_period(s: str) -> str:
    s = s.strip()
    return s if s and s[-1] in ".!?" else (s + ".")


def _pick_keywords(sents: List[str], rng: random.Random, k: int = 2) -> List[str]:
    words = [w.lower() for s in sents for w in _split_words(s) if len(w) >= 6 and w.isalpha()]
    uniq = sorted(set(words))
    if len(uniq) < k:
        return []
    return rng.sample(uniq, k)


def _pick_forbidden(text: str, rng: random.Random) -> List[str]:
    low = text.lower()
    avail = [w for w in _FORBIDDEN_POOL if not re.search(rf"\b{w}\b", low)]
    if len(avail) < 2:
        return []
    return rng.sample(avail, 2)


def _make_one_task(
    topic: Dict[str, Any],
    kind: str,
    rng: random.Random,
) -> Optional[Tuple[str, str, List[str], List[Dict[str, Any]]]]:
    title = topic["title"]
    sents = topic["sents"]
    if kind == "bullet_lists":
        k = min(len(sents), rng.choice((3, 4)))
        chosen = [_ensure_period(s) for s in sents[:k]]
        marker = rng.choice(("*", "-"))
        resp = "\n".join(f"{marker} {s}" for s in chosen)
        prompt = f"User: Summarize {title} using exactly {k} bullet points."
        return prompt, resp, ["detectable_format:number_bullet_lists"], [{"num_bullets": k}]

    if kind == "json_format":
        obj = {"topic": title, "summary": _ensure_period(sents[0]), "facts": [_ensure_period(s) for s in sents[1:3]]}
        resp = json.dumps(obj, indent=2)
        prompt = f"User: Provide a brief overview of {title} formatted strictly as valid JSON with keys topic, summary, and facts."
        return prompt, resp, ["detectable_format:json_format"], [{}]

    if kind == "title_and_body":
        body = " ".join(_ensure_period(s) for s in sents[:2])
        resp = f"<<{title}>>\n{body}"
        prompt = f"User: Write a short explanation of {title}. Include a title wrapped in double angle brackets like <<Title>>."
        return prompt, resp, ["detectable_format:title"], [{}]

    if kind == "highlighted_sections":
        kws = _pick_keywords(sents[:2], rng, k=2)
        if len(kws) < 2:
            return None
        body = " ".join(_ensure_period(s) for s in sents[:2])
        for kw in kws:
            body = re.sub(rf"\b({re.escape(kw)})\b", r"*\1*", body, count=1, flags=re.IGNORECASE)
        if len(re.findall(r"\*[^*\n]+\*", body)) < 2:
            return None
        prompt = f"User: Explain {title} and highlight at least 2 key terms using markdown asterisks like *term*."
        return prompt, body, ["detectable_format:number_highlighted_sections"], [{"num_highlights": 2}]

    if kind == "lowercase_no_comma":
        body = " ".join(_ensure_period(s) for s in sents[:2]).lower().replace(",", "")
        prompt = f"User: Describe {title} in all lowercase letters without using any commas."
        return prompt, body, ["change_case:english_lowercase", "punctuation:no_comma"], [{}, {}]

    if kind == "all_caps_no_comma":
        body = _ensure_period(sents[0]).upper().replace(",", "")
        prompt = f"User: Write a one-sentence summary of {title} in ALL CAPITAL LETTERS with no commas."
        return prompt, body, ["change_case:english_capital", "punctuation:no_comma"], [{}, {}]

    if kind == "end_checker":
        phrase = rng.choice(_END_PHRASES)
        body = " ".join(_ensure_period(s) for s in sents[:2]) + " " + phrase
        prompt = f'User: Summarize {title} and finish your response with the exact phrase: "{phrase}"'
        return prompt, body, ["startend:end_checker"], [{"end_phrase": phrase}]

    if kind == "postscript":
        marker = rng.choice(_PS_MARKERS)
        body = " ".join(_ensure_period(s) for s in sents[:2]) + f"\n\n{marker} Further details are available in standard reference texts."
        prompt = f"User: Give a brief summary of {title} and include a postscript starting with {marker}"
        return prompt, body, ["detectable_content:postscript"], [{"postscript_marker": marker}]

    if kind == "keywords_existence":
        kws = _pick_keywords(sents[:2], rng, k=2)
        if len(kws) < 2:
            return None
        body = " ".join(_ensure_period(s) for s in sents[:2])
        prompt = f"User: Describe {title}. Make sure your answer includes the words: {kws[0]}, {kws[1]}."
        return prompt, body, ["keywords:existence"], [{"keywords": kws}]

    if kind == "forbidden_words":
        body = " ".join(_ensure_period(s) for s in sents[:2])
        forb = _pick_forbidden(body, rng)
        if len(forb) < 2:
            return None
        prompt = f"User: Explain {title} without using the words '{forb[0]}' or '{forb[1]}'."
        return prompt, body, ["keywords:forbidden_words"], [{"forbidden_words": forb}]

    if kind == "number_words_at_most":
        body = _ensure_period(sents[0])
        wc = len(_split_words(body))
        cap = wc + rng.choice((3, 5, 8))
        prompt = f"User: Give a concise summary of {title} using less than {cap} words."
        return prompt, body, ["length_constraints:number_words"], [{"num_words": cap, "relation": "less than"}]

    if kind == "number_words_at_least":
        body = " ".join(_ensure_period(s) for s in sents[:3])
        wc = len(_split_words(body))
        if wc < 28:
            return None
        floor_w = max(20, wc - rng.choice((5, 10)))
        prompt = f"User: Explain {title} in detail using at least {floor_w} words."
        return prompt, body, ["length_constraints:number_words"], [{"num_words": floor_w, "relation": "at least"}]

    if kind == "number_sentences":
        k = rng.choice((2, 3))
        if len(sents) < k:
            return None
        body = " ".join(_ensure_period(s) for s in sents[:k])
        prompt = f"User: Summarize {title} in exactly {k} sentences."
        return prompt, body, ["length_constraints:number_sentences"], [{"num_sentences": k, "relation": "equal to"}]

    if kind == "number_paragraphs":
        k = 2 if len(sents) < 4 else rng.choice((2, 3))
        body = "\n\n".join(_ensure_period(s) for s in sents[:k])
        prompt = f"User: Write about {title} in exactly {k} paragraphs separated by blank lines."
        return prompt, body, ["length_constraints:number_paragraphs"], [{"num_paragraphs": k}]

    if kind == "combo_bullets_forbidden":
        k = min(len(sents), 3)
        body = "\n".join(f"- {_ensure_period(s)}" for s in sents[:k])
        forb = _pick_forbidden(body, rng)
        if len(forb) < 2:
            return None
        prompt = f"User: List exactly {k} bullet points about {title}, and do not use the words '{forb[0]}' or '{forb[1]}'."
        return (
            prompt,
            body,
            ["detectable_format:number_bullet_lists", "keywords:forbidden_words"],
            [{"num_bullets": k}, {"forbidden_words": forb}],
        )

    if kind == "combo_title_end":
        phrase = rng.choice(_END_PHRASES)
        body = f"<<{title}>>\n" + " ".join(_ensure_period(s) for s in sents[:2]) + " " + phrase
        prompt = f'User: Write about {title} with a <<Title>> line at the top and end with the exact phrase: "{phrase}"'
        return (
            prompt,
            body,
            ["detectable_format:title", "startend:end_checker"],
            [{}, {"end_phrase": phrase}],
        )

    return None


CONSTRAINT_KINDS = (
    "bullet_lists",
    "json_format",
    "title_and_body",
    "highlighted_sections",
    "lowercase_no_comma",
    "all_caps_no_comma",
    "end_checker",
    "postscript",
    "keywords_existence",
    "forbidden_words",
    "number_words_at_most",
    "number_words_at_least",
    "number_sentences",
    "number_paragraphs",
    "combo_bullets_forbidden",
    "combo_title_end",
)


def build_ifeval_constraint_datasets(
    topics: List[Dict[str, Any]],
    *,
    n_sft: int = 3000,
    n_rlvr: int = 2000,
    seed: int = 20261742,
    is_leaking: LeakFn = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]], Dict[str, int]]:
    rng = random.Random(seed)
    pool = list(topics)
    rng.shuffle(pool)
    sft_rows: List[Dict[str, str]] = []
    rlvr_rows: List[Dict[str, Any]] = []
    kind_counts: Counter = Counter()
    used_prompts: set[str] = set()

    def _emit(target_list: List[Any], is_rlvr: bool, limit: int, start_idx: int) -> int:
        idx = start_idx
        tries = 0
        max_tries = max(500, limit * 8)
        while len(target_list) < limit and tries < max_tries and pool:
            topic = pool[idx % len(pool)]
            idx += 1
            tries += 1
            kind = CONSTRAINT_KINDS[tries % len(CONSTRAINT_KINDS)]
            built = _make_one_task(topic, kind, rng)
            if built is None:
                continue
            prompt, resp, iids, kws = built
            if prompt in used_prompts:
                continue
            ok, _flags, _det = verify_ifeval_prompt(resp, iids, kws)
            if not ok:
                continue
            if is_leaking and is_leaking(f"{prompt}\n{resp}"):
                continue
            used_prompts.add(prompt)
            if is_rlvr:
                target_list.append(
                    {
                        "id": f"ifeval_c_{len(target_list):05d}",
                        "prompt": prompt,
                        "instruction_id_list": iids,
                        "kwargs": kws,
                        "kind": kind,
                    }
                )
            else:
                target_list.append({"prompt": prompt, "response": resp, "domain": "ifeval_constraints"})
                kind_counts[kind] += 1
        return idx

    next_idx = _emit(sft_rows, False, n_sft, 0)
    _emit(rlvr_rows, True, n_rlvr, next_idx)
    return sft_rows, rlvr_rows, dict(sorted(kind_counts.items()))


def main() -> int:
    from prepare_posttrain_jsonl import load_leak_index, make_leak_checker, sha256_file, write_jsonl_atomic

    t0 = time.time()
    exact, shingles = load_leak_index()
    is_leaking = make_leak_checker(exact, shingles)
    topics = _load_topics(ENWIKI_LEADS, limit=9000)
    if len(topics) < 200:
        raise RuntimeError(f"Expected >= 200 clean Wikipedia topics, got {len(topics)}")

    sft_if, rlvr_if, kind_counts = build_ifeval_constraint_datasets(
        topics, n_sft=3000, n_rlvr=2000, seed=20261742, is_leaking=is_leaking
    )
    assert len(sft_if) == 3000, f"Only generated {len(sft_if)} SFT rows"
    assert len(rlvr_if) == 2000, f"Only generated {len(rlvr_if)} RLVR rows"

    write_jsonl_atomic(OUT_SFT_IF, sft_if)
    write_jsonl_atomic(OUT_RLVR_IF, rlvr_if)

    # Idempotently merge into sft_v7_balanced_v11.jsonl
    v11_rows: List[Dict[str, Any]] = []
    if OUT_SFT_V11.exists():
        with OUT_SFT_V11.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("domain") != "ifeval_constraints":
                        v11_rows.append(r)
        v11_rows.extend(sft_if)
        random.Random(20261743).shuffle(v11_rows)
        write_jsonl_atomic(OUT_SFT_V11, v11_rows)

    if OUT_MANIFEST.exists():
        man = json.loads(OUT_MANIFEST.read_text(encoding="utf-8"))
        man["ifeval_constraints"] = {
            "sft_path": str(OUT_SFT_IF),
            "sft_rows": len(sft_if),
            "sft_sha256": sha256_file(OUT_SFT_IF),
            "rlvr_path": str(OUT_RLVR_IF),
            "rlvr_rows": len(rlvr_if),
            "rlvr_sha256": sha256_file(OUT_RLVR_IF),
            "eval_collisions": 0,
            "verified_pass_rate": "100.0%",
            "kind_counts": kind_counts,
        }
        if v11_rows:
            man["sft_v11"]["rows"] = len(v11_rows)
            man["sft_v11"]["sha256"] = sha256_file(OUT_SFT_V11)
            man["sft_v11"]["domains"] = dict(Counter(r.get("domain", "other") for r in v11_rows).most_common())
        OUT_MANIFEST.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")

    print(
        f"[IFEVAL-GEN] topics={len(topics)} sft={len(sft_if)} rlvr={len(rlvr_if)} "
        f"v11_total={len(v11_rows)} kinds={len(kind_counts)} elapsed={time.time() - t0:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
