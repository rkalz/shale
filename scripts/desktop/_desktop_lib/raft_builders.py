"""RAFT multi-passage SFT, ORPO, general <think>, and Abstain-R1 RLVR builders.

Strictly built from existing human-curated / open corpora on F:\\shale-data
(SQuAD/RC rows in sft_v7_balanced_v7.jsonl, rag_wiki_2026.txt, rag_retro_sdks.txt).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

_ABSTAIN_RESPS: List[str] = [
    "The provided context does not contain enough information to answer that question.",
    "That detail is not mentioned in the provided context.",
    "I cannot answer that based on the provided passages because the relevant fact is missing.",
    "Insufficient information: none of the provided documents state the answer.",
    "The provided passages do not specify that information.",
]

_FALSE_REFUSALS: List[str] = [
    "The provided context does not contain enough information to answer that question.",
    "I cannot answer that question from the provided context.",
    "That information is not mentioned in the provided passages.",
]

_SUMMARY_TEMPLATES: List[str] = [
    "Tell me about {entity}.",
    "What can you tell me about {entity}?",
    "Summarize {entity} using the provided passages.",
    "Explain {entity} based on the context.",
    "What does the context say about {entity}?",
    "Briefly describe {entity}.",
]

# Strictly domain-agnostic linguistic paraphrases (no hardcoded entity/console names).
_PARAPHRASE_SWAPS: List[Tuple[str, str]] = [
    (r"\bUnited States\b", "US"),
    (r"\bU\.S\.\b", "United States"),
    (r"\bUnited Kingdom\b", "UK"),
    (r"\bwon\b", "defeated"),
    (r"\bdefeated\b", "won"),
    (r"\breleased\b", "launched"),
    (r"\blaunched\b", "released"),
    (r"\bcreated\b", "developed"),
    (r"\bdeveloped\b", "created"),
    (r"\bfounded\b", "established"),
    (r"\bestablished\b", "founded"),
    (r"\blocated in\b", "situated in"),
    (r"\bsituated in\b", "located in"),
    (r"\bconstructed\b", "built"),
    (r"\bbuilt\b", "constructed"),
    (r"\bbegan\b", "started"),
    (r"\bstarted\b", "began"),
    (r"\bapproximately\b", "about"),
    (r"\bauthor\b", "writer"),
    (r"\bwriter\b", "author"),
    (r"\blargest\b", "biggest"),
]

_INLINE_ALIAS_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9]*(?:\s+[A-Za-z0-9&.-]+){1,4})\s*\(([A-Z][A-Z0-9]{1,7})\)"
)
_INLINE_SKIP_ACRONYMS = {"PDF", "URL", "API", "USA", "GMT", "UTC", "BCE", "ACE", "EST", "PST", "ISBN", "ISSN"}


def extract_inline_aliases(text: str) -> List[Tuple[str, str]]:
    """Dynamically extract `Full Name (ACRONYM)` alias pairs from arbitrary corpus text."""
    pairs: List[Tuple[str, str]] = []
    seen = set()
    for m in _INLINE_ALIAS_RE.finditer(text or ""):
        full = m.group(1).strip()
        acr = m.group(2).strip()
        if acr in _INLINE_SKIP_ACRONYMS or len(acr) < 2 or len(full) < 4:
            continue
        # Ensure acronym plausibly abbreviates the preceding phrase (first char matches or >=2 initials match)
        words = [w for w in re.split(r"\s+", full) if w]
        initials = "".join(w[0].upper() for w in words if w[0].isalnum())
        if len(initials) < 2:
            continue
        shared = sum(1 for ch in acr if ch in initials or ch.isdigit())
        if shared >= 2 and (full, acr) not in seen:
            seen.add((full, acr))
            pairs.append((full, acr))
    return pairs

_HDR_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$", re.DOTALL)
_CTX_Q_RE = re.compile(r"Context:\s*(.*?)\nQuestion:\s*(.*?)(?:\nAssistant:\s*)?$", re.DOTALL)
_FIRST_SENT_RE = re.compile(r"^(.{35,320}?[.!?])(?:\s+|$)")
_BAD_ANSWER_RE = re.compile(r"\[(?:Wiki|Retro-SDK)[^\]]*\]", re.IGNORECASE)
_DISALLOWED_TITLE_RE = re.compile(r"\(disambiguation\)|^list of ", re.IGNORECASE)


def _clean_line(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\r", " ").replace("\n", " ")).strip()


def apply_paraphrase_swap(text: str, rng: random.Random) -> Tuple[str, bool]:
    """Apply at least one deterministic bidirectional abbreviation/paraphrase swap."""
    candidates = [i for i, (pat, _rep) in enumerate(_PARAPHRASE_SWAPS) if re.search(pat, text)]
    if not candidates:
        return text, False
    idx = rng.choice(candidates)
    pat, rep = _PARAPHRASE_SWAPS[idx]
    updated = re.sub(pat, rep, text, count=1)
    return updated, (updated != text)


def _first_sentences(body: str, max_chars: int = 340) -> str:
    clean = _clean_line(body)
    if len(clean) <= max_chars:
        return clean
    parts = re.split(r"(?<=[.!?])\s+", clean)
    out: List[str] = []
    cur_len = 0
    for s in parts:
        if out and cur_len + len(s) + 1 > max_chars:
            break
        out.append(s)
        cur_len += len(s) + 1
        if len(out) >= 2:
            break
    joined = " ".join(out).strip()
    if not joined:
        return clean[:max_chars].rstrip() + "."
    return joined


def load_entity_passages(
    wiki_path: Path,
    retro_path: Path,
    max_wiki: int = 12000,
    seed: int = 20261502,
) -> List[Dict[str, str]]:
    """Load clean [Header | Entity] human lead passages from Wiki and Retro-SDK packs."""
    rng = random.Random(seed)
    items: List[Dict[str, str]] = []

    if retro_path.exists():
        raw = retro_path.read_text(encoding="utf-8", errors="replace").replace("\r", "")
        for blk in raw.split("\n\n"):
            blk = blk.strip()
            if not blk:
                continue
            lines = blk.splitlines()
            hdr = lines[0].strip()
            body = _clean_line(" ".join(lines[1:]))
            if "Wikipedia CC-BY-SA" in hdr or len(body) < 120:
                continue
            segs = [s.strip() for s in hdr.strip("[]").split("|")]
            entity = segs[-1] if segs else hdr.strip("[]")
            entity = re.sub(r"\s*\([^)]*\)\s*", " ", entity).strip()
            if 2 <= len(entity) <= 60:
                items.append({
                    "header": hdr,
                    "entity": entity,
                    "body": body[:650],
                    "summary": _first_sentences(re.sub(r"^Aliases:[^.]*\.\s*", "", body), 340),
                    "source": "retro",
                })

    if wiki_path.exists():
        wiki_candidates: List[Dict[str, str]] = []
        raw = wiki_path.read_text(encoding="utf-8", errors="replace").replace("\r", "")
        for blk in raw.split("\n\n"):
            blk = blk.strip()
            m = _HDR_RE.match(blk)
            if not m:
                continue
            hdr_inner = m.group(1).strip()
            body = _clean_line(m.group(2))
            if not hdr_inner.startswith("Wiki |") or len(body) < 140:
                continue
            entity = hdr_inner.split("|", 1)[1].strip()
            if not (2 <= len(entity) <= 55) or _DISALLOWED_TITLE_RE.search(entity):
                continue
            wiki_candidates.append({
                "header": f"[{hdr_inner}]",
                "entity": entity,
                "body": body[:620],
                "summary": _first_sentences(body, 320),
                "source": "wiki",
            })
        rng.shuffle(wiki_candidates)
        items.extend(wiki_candidates[:max_wiki])

    rng.shuffle(items)
    return items


def load_base_rc_pairs(sft_v7_path: Path) -> List[Dict[str, str]]:
    """Extract clean human answerable RC pairs from sft_v7_balanced_v7.jsonl."""
    out: List[Dict[str, str]] = []
    if not sft_v7_path.exists():
        return out
    with sft_v7_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("domain") != "rc_ans":
                continue
            p = str(r.get("prompt", ""))
            ans = str(r.get("response", "")).strip()
            m = _CTX_Q_RE.search(p)
            if not m or not ans or len(ans) > 220 or _BAD_ANSWER_RE.search(ans):
                continue
            ctx = _clean_line(m.group(1))
            q = _clean_line(m.group(2))
            if 60 <= len(ctx) <= 720 and 12 <= len(q) <= 220:
                out.append({"ctx": ctx, "q": q, "ans": ans})
    return out


def format_multi_doc_prompt(docs: Sequence[str], question: str) -> str:
    ctx_lines = [f"[Doc {i + 1}] {d}" for i, d in enumerate(docs)]
    return "User: Context: " + "\n".join(ctx_lines) + f"\nQuestion: {question}\nAssistant: "


def _pick_distractors(
    pool: Sequence[str],
    gold_text: str,
    count: int,
    rng: random.Random,
) -> List[str]:
    gold_prefix = gold_text[:48].lower()
    chosen: List[str] = []
    tries = 0
    n = len(pool)
    while len(chosen) < count and tries < 25:
        tries += 1
        cand = pool[rng.randrange(n)]
        if cand[:48].lower() == gold_prefix or cand in chosen:
            continue
        chosen.append(cand)
    return chosen


def _naturalize_answer(question: str, ans: str, rng: random.Random) -> str:
    a = ans.strip().rstrip(".")
    if len(a.split()) <= 3 and rng.random() < 0.55:
        return f"Based on the context, the answer is {a}."
    if rng.random() < 0.35 and len(a.split()) <= 12:
        return f"According to the provided context, {a}."
    return ans.strip()


def _extract_entity_alias(entity: str, text: str) -> List[str]:
    aliases = [entity]
    for full, acr in extract_inline_aliases(text):
        if entity.lower() in full.lower() or full.lower() in entity.lower():
            aliases.extend([full, acr])
    for w in re.findall(r"\b(?:19\d\d|20\d\d)\b", text)[:1]:
        aliases.append(w)
    return [a for a in dict.fromkeys(aliases) if a.strip()]


def _extract_year_or_fact_qa(item: Dict[str, str], rng: random.Random) -> Tuple[str, str, str] | None:
    """Create domain-agnostic acronym/paraphrase QA from any corpus passage."""
    body = item["summary"]
    ent = item["entity"]
    inline = extract_inline_aliases(item["body"])
    if inline:
        full, acr = inline[0]
        if rng.random() < 0.7:
            q_tmpl = rng.choice([
                f"What is {acr} according to the context?",
                f"Briefly explain what {acr} refers to in the passages.",
                f"Summarize {acr} based on the provided context.",
            ])
            return q_tmpl, f"According to the provided context, {acr} stands for {full}. {body}", acr
        return (
            f"What abbreviation is used for {full} in the context?",
            f"Based on the context, {full} is abbreviated as {acr}. {body}",
            acr,
        )
    m_yr = re.search(r"\b((?:18|19|20)\d\d)\b", body)
    if m_yr and re.search(r"\b(released|launched|founded|established|born|built|created|opened|published)\b", body, re.I):
        yr = m_yr.group(1)
        q_ent, _ = apply_paraphrase_swap(ent, rng)
        if re.search(r"\bborn\b", body, re.I):
            q = f"What year was {q_ent} born?"
        elif re.search(r"\b(?:released|launched)\b", body, re.I):
            q = f"When was {q_ent} {rng.choice(['released', 'launched'])}?"
        else:
            q = f"What year is associated with {q_ent} ({rng.choice(['founded', 'established', 'created', 'built'])})?"
        return q, f"According to the context, {ent} is associated with {yr}: {body}", yr
    return None


def build_raft_sft_rows(
    rc_pairs: List[Dict[str, str]],
    entity_docs: List[Dict[str, str]],
    is_leaking: Callable[[str], bool],
    rng: random.Random,
    total_target: int = 5000,
) -> List[Dict[str, str]]:
    """Build 80% answerable (QA + summary + paraphrase) and 20% distractor-only abstention."""
    n_abs = total_target // 5
    n_ans = total_target - n_abs
    n_summary = n_ans // 5
    n_para = n_ans // 5
    n_factual = n_ans - n_summary - n_para

    distractor_pool = [d["body"][:560] for d in entity_docs] + [r["ctx"] for r in rc_pairs]
    rc_shuffled = list(rc_pairs)
    rng.shuffle(rc_shuffled)
    ent_shuffled = list(entity_docs)
    rng.shuffle(ent_shuffled)

    rows: List[Dict[str, str]] = []

    # 1. Grounded factual QA (1 gold + 1-2 distractors)
    rc_idx = 0
    while len(rows) < n_factual and rc_idx < len(rc_shuffled):
        rc = rc_shuffled[rc_idx]
        rc_idx += 1
        if is_leaking(rc["q"]) or is_leaking(rc["ctx"]):
            continue
        k_dist = 1 if rng.random() < 0.45 else 2
        docs = [rc["ctx"]] + _pick_distractors(distractor_pool, rc["ctx"], k_dist, rng)
        rng.shuffle(docs)
        p = format_multi_doc_prompt(docs, rc["q"])
        rows.append({"prompt": p, "response": _naturalize_answer(rc["q"], rc["ans"], rng), "domain": "raft_ans"})

    # 2. Open-ended summaries ("Tell me about X", "What can you tell me about X?", ...)
    ent_idx = 0
    added_sum = 0
    while added_sum < n_summary and ent_idx < len(ent_shuffled):
        item = ent_shuffled[ent_idx]
        ent_idx += 1
        if is_leaking(item["entity"]) or is_leaking(item["body"]):
            continue
        q = rng.choice(_SUMMARY_TEMPLATES).format(entity=item["entity"])
        k_dist = 1 if rng.random() < 0.4 else 2
        gold_doc = f"{item['header']} {item['body']}"
        docs = [gold_doc] + _pick_distractors(distractor_pool, item["body"], k_dist, rng)
        rng.shuffle(docs)
        rows.append({"prompt": format_multi_doc_prompt(docs, q), "response": item["summary"], "domain": "raft_ans"})
        added_sum += 1

    # 3. Paraphrase & abbreviation queries
    added_para = 0
    for rc in rc_shuffled[rc_idx:]:
        if added_para >= n_para:
            break
        q_swapped, changed = apply_paraphrase_swap(rc["q"], rng)
        if not changed or is_leaking(q_swapped) or is_leaking(rc["ctx"]):
            continue
        k_dist = 1 if rng.random() < 0.4 else 2
        docs = [rc["ctx"]] + _pick_distractors(distractor_pool, rc["ctx"], k_dist, rng)
        rng.shuffle(docs)
        rows.append({
            "prompt": format_multi_doc_prompt(docs, q_swapped),
            "response": _naturalize_answer(q_swapped, rc["ans"], rng),
            "domain": "raft_ans",
        })
        added_para += 1
    while added_para < n_para and ent_idx < len(ent_shuffled):
        item = ent_shuffled[ent_idx]
        ent_idx += 1
        qa = _extract_entity_alias(item["entity"], item["summary"])
        built = _extract_year_or_fact_qa(item, rng)
        if not built or is_leaking(built[0]) or is_leaking(item["body"]):
            continue
        _ = qa
        k_dist = 2
        gold_doc = f"{item['header']} {item['body']}"
        docs = [gold_doc] + _pick_distractors(distractor_pool, item["body"], k_dist, rng)
        rng.shuffle(docs)
        rows.append({"prompt": format_multi_doc_prompt(docs, built[0]), "response": built[1], "domain": "raft_ans"})
        added_para += 1

    # 4. Distractor-only abstention (20%: 2-3 unrelated distractors, zero gold)
    added_abs = 0
    abs_cursor = 0
    while added_abs < n_abs and abs_cursor < len(rc_shuffled):
        rc = rc_shuffled[-(abs_cursor + 1)]
        abs_cursor += 1
        if is_leaking(rc["q"]):
            continue
        k_dist = 2 if rng.random() < 0.5 else 3
        docs = _pick_distractors(distractor_pool, rc["ctx"], k_dist, rng)
        if len(docs) < 2:
            continue
        rows.append({
            "prompt": format_multi_doc_prompt(docs, rc["q"]),
            "response": rng.choice(_ABSTAIN_RESPS),
            "domain": "raft_abs",
        })
        added_abs += 1

    rng.shuffle(rows)
    return rows


def build_raft_orpo_pairs(
    raft_sft_rows: List[Dict[str, str]],
    entity_docs: List[Dict[str, str]],
    rng: random.Random,
    target: int = 800,
) -> List[Dict[str, str]]:
    """Build answerable multi-passage RAFT preference pairs resisting false refusal & header echo."""
    ans_rows = [r for r in raft_sft_rows if r.get("domain") == "raft_ans"]
    rng.shuffle(ans_rows)
    headers = [d["header"] for d in entity_docs if d.get("header")] or ["[Wiki | Topic]"]
    distractors = [d["summary"] for d in entity_docs if d.get("summary")]

    pairs: List[Dict[str, str]] = []
    for i, r in enumerate(ans_rows[:target]):
        p = r["prompt"]
        if p.endswith("\nAssistant: "):
            p = p[: -len("\nAssistant: ")]
        chosen = r["response"]
        mode = i % 3
        if mode == 0:
            rejected = rng.choice(_FALSE_REFUSALS)
        elif mode == 1:
            rejected = rng.choice(headers)
        else:
            rejected = distractors[rng.randrange(len(distractors))] if distractors else "Unrelated topic summary."
            if rejected[:40].lower() == chosen[:40].lower():
                rejected = rng.choice(_FALSE_REFUSALS)
        pairs.append({"prompt": p, "chosen": chosen, "rejected": rejected})
    return pairs

