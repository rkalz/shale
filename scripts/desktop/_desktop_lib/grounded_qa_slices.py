"""Yes/No grounded QA, false-premise correction, and forum meta-chatter filtering.

Strictly built from existing human-curated / open corpora on F:\\shale-data
with zero external LLM distillation.
"""

from __future__ import annotations

import random
import re
from typing import Callable, Dict, List, Sequence, Tuple

FORUM_META_RE = re.compile(
    r"(?:don'?t have (?:enough |the )?reputation|"
    r"reputation to (?:comment|post|upvote|vote)|"
    r"not sure (?:my|if the) title is|"
    r"sorry if this is a (?:stupid|basic|duplicate) question|"
    r"(?:marked|closed|closing|flagged) as (?:a )?duplicate|"
    r"\b(?:up|down)vot(?:e|ed|es|ing)\b|"
    r"\baccepted answer\b|"
    r"\baccept (?:my|this|the) answer\b|"
    r"\bflag this (?:post|question|answer)\b|"
    r"closed as off[- ]topic|"
    r"please upvote|thanks in advance|edit:\s*thanks for|"
    r"belongs on (?:superuser|serverfault|meta)|"
    r"off[- ]topic for stack\s*(?:overflow|exchange)|"
    r"\bstack\s*(?:overflow|exchange) (?:community|moderators?|policy)\b)",
    re.IGNORECASE,
)

_PROMPT_HAS_OPTS_RE = re.compile(r"(?:\boptions?:|(?:\(|^|\n|\s)[A-E][\)\.])", re.IGNORECASE)
_RESP_MC_LEAK_RE = re.compile(
    r"(?:^\s*(?:option\s+[A-E]\.?|[A-E]\)|answer:\s*[A-E]\.?)\s*$|\brefers to option\s+[A-E]\b|\bthe correct answer is option\s+[A-E]\b)",
    re.IGNORECASE,
)
_PROMPT_WANTS_URL_RE = re.compile(r"\b(?:https?|url|link|website|webpage|domain|cite|source|html)\b", re.IGNORECASE)
_URL_FRAG_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def is_truncated_opener(prompt: str, response: str, domain: str = "gen_writ") -> bool:
    """Detect single-line severed lead-in responses ending with ':' or ','."""
    _ = (prompt, domain)
    t = (response or "").strip()
    if not t or "\n" in t or len(t) > 140:
        return False
    if "```" in t or "####" in t or "{" in t:
        return False
    if t.endswith(":") and len(t.split()) <= 24:
        return True
    if t.endswith(",") and len(t.split()) <= 4:
        return True
    return False


def has_unprompted_mc_leak(prompt: str, response: str) -> bool:
    """Detect bare exam/MC labels when the prompt supplies no options."""
    if _PROMPT_HAS_OPTS_RE.search(prompt or ""):
        return False
    return bool(_RESP_MC_LEAK_RE.search(response or ""))


def strip_unrequested_urls(prompt: str, text: str, domain: str = "gen_writ") -> Tuple[str, bool]:
    """Remove orphaned URL fragments from open-ended chat when the prompt does not ask for URLs."""
    if domain not in ("gen_writ", "orpo") or _PROMPT_WANTS_URL_RE.search(prompt or ""):
        return text, False
    if not _URL_FRAG_RE.search(text or ""):
        return text, False
    cleaned = _URL_FRAG_RE.sub("", text)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, (cleaned != (text or "").strip())

_YEAR_RE = re.compile(r"\b(1[89]\d\d|20[0-2]\d)\b")
_VERBS_RE = re.compile(
    r"\b(released|launched|founded|established|born|built|created|opened|published|introduced|completed)\b",
    re.IGNORECASE,
)
_IS_WAS_RE = re.compile(r"^([A-Z][^.?!]{2,55}?)\s+(is|was|are|were)\s+(a|an|the)\s+([^.;]{6,90})[.;]", re.UNICODE)
_FALSE_REFUSALS: List[str] = [
    "The provided context does not contain enough information to answer that question.",
    "I cannot answer that question from the provided context.",
    "That information is not mentioned in the provided passages.",
]


def has_forum_meta_chatter(text: str) -> bool:
    return bool(FORUM_META_RE.search(text or ""))


def strip_forum_meta_chatter(text: str) -> Tuple[str, bool]:
    """Drop sentences/lines containing StackExchange/forum meta-chatter."""
    if not text or not FORUM_META_RE.search(text):
        return text, False
    lines = text.split("\n")
    kept_lines: List[str] = []
    changed = False
    for ln in lines:
        if not FORUM_META_RE.search(ln):
            kept_lines.append(ln)
            continue
        sents = re.split(r"(?<=[.!?])\s+", ln)
        clean_sents = [s for s in sents if not FORUM_META_RE.search(s)]
        if clean_sents:
            kept_lines.append(" ".join(clean_sents))
        changed = True
    out = "\n".join(kept_lines).strip()
    return out, changed


def _format_docs(docs: Sequence[str], question: str) -> str:
    ctx_lines = [f"[Doc {i + 1}] {d}" for i, d in enumerate(docs)]
    return "User: Context: " + "\n".join(ctx_lines) + f"\nQuestion: {question}\nAssistant: "


def _pick_distractors(pool: Sequence[str], gold_text: str, count: int, rng: random.Random) -> List[str]:
    gold_pfx = gold_text[:48].lower()
    out: List[str] = []
    tries = 0
    n = len(pool)
    while len(out) < count and tries < 25:
        tries += 1
        cand = pool[rng.randrange(n)]
        if cand[:48].lower() == gold_pfx or cand in out:
            continue
        out.append(cand)
    return out


def _wrong_year(yr_str: str, rng: random.Random) -> str:
    yr = int(yr_str)
    delta = rng.choice([-17, -12, -9, -6, -4, 4, 7, 11, 15, 22])
    cand = yr + delta
    if cand > 2025:
        cand = yr - abs(delta)
    if cand < 1700:
        cand = yr + abs(delta)
    return str(cand)


def _wrong_category(entity: str, pool_entities: Sequence[Tuple[str, str]], rng: random.Random) -> Tuple[str, str] | None:
    for _ in range(15):
        other_ent, other_cat = pool_entities[rng.randrange(len(pool_entities))]
        if other_ent.lower() != entity.lower() and other_cat.lower() not in entity.lower():
            return other_ent, other_cat
    return None


def build_yesno_grounded_qa(
    entity_docs: List[Dict[str, str]],
    rc_pairs: List[Dict[str, str]],
    is_leaking: Callable[[str], bool],
    rng: random.Random,
    sft_target: int = 500,
    orpo_target: int = 150,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Build BoolQ-style Yes/No + 1-2 sentence grounded explanation SFT and ORPO pairs."""
    distractor_pool = [d["body"][:520] for d in entity_docs] + [r["ctx"] for r in rc_pairs]
    defs: List[Tuple[Dict[str, str], str, str, str, str]] = []
    for d in entity_docs:
        summ = d.get("summary", "")
        if len(summ) < 40 or is_leaking(d["entity"]) or is_leaking(summ):
            continue
        m = _IS_WAS_RE.match(summ)
        if m:
            subj, cop, art, pred = m.group(1).strip(), m.group(2).lower(), m.group(3).lower(), m.group(4).strip()
            if 3 <= len(subj) <= 45 and 8 <= len(pred) <= 85 and not pred.lower().startswith("not "):
                defs.append((d, subj, cop, f"{art} {pred}", pred))
    rng.shuffle(defs)
    cat_pool = [(subj, pred_art) for _d, subj, _c, pred_art, _p in defs[:2000]]

    sft_rows: List[Dict[str, str]] = []
    orpo_pairs: List[Dict[str, str]] = []

    def _add_pair(docs: List[str], q: str, resp: str, bare_span: str, is_yes: bool) -> None:
        prompt = _format_docs(docs, q)
        sft_rows.append({"prompt": prompt, "response": resp, "domain": "raft_yesno"})
        if len(orpo_pairs) < orpo_target:
            rej = bare_span if (rng.random() < 0.55 and bare_span) else rng.choice(_FALSE_REFUSALS)
            orpo_pairs.append({
                "prompt": prompt[: -len("\nAssistant: ")],
                "chosen": resp,
                "rejected": rej,
            })

    # Half definition Yes/No, half year-verification Yes/No
    half_def = (sft_target * 3) // 5
    for i, (d, subj, cop, pred_art, pred_raw) in enumerate(defs):
        if len(sft_rows) >= half_def:
            break
        gold_doc = f"{d['header']} {d['body']}"
        k_dist = 1 if rng.random() < 0.45 else 2
        docs = [gold_doc] + _pick_distractors(distractor_pool, d["body"], k_dist, rng)
        rng.shuffle(docs)
        lead_cap = cop.capitalize()
        if i % 2 == 0:
            q = f"{lead_cap} {subj} {pred_art}?"
            resp = f"Yes — according to the provided context, {d['summary']}"
            _add_pair(docs, q, resp, pred_raw.split()[0], True)
        else:
            picked = _wrong_category(subj, cat_pool, rng)
            if not picked:
                continue
            _other_ent, wrong_pred = picked
            if wrong_pred.lower()[:12] == pred_art.lower()[:12]:
                continue
            q = f"{lead_cap} {subj} {wrong_pred}?"
            resp = f"No — the provided context states that {d['summary']}"
            _add_pair(docs, q, resp, pred_raw.split()[0], False)

    # Year-based Yes/No grounded QA
    ent_shuf = list(entity_docs)
    rng.shuffle(ent_shuf)
    for i, d in enumerate(ent_shuf):
        if len(sft_rows) >= sft_target:
            break
        summ = d.get("summary", "")
        if len(summ) < 40 or is_leaking(d["entity"]) or is_leaking(summ):
            continue
        m_yr = _YEAR_RE.search(summ)
        m_vb = _VERBS_RE.search(summ)
        if not (m_yr and m_vb):
            continue
        yr = m_yr.group(1)
        vb = m_vb.group(1).lower()
        ent = d["entity"]
        gold_doc = f"{d['header']} {d['body']}"
        docs = [gold_doc] + _pick_distractors(distractor_pool, d["body"], 1 if i % 2 == 0 else 2, rng)
        rng.shuffle(docs)
        if i % 2 == 0:
            q = f"Was {ent} {vb} in {yr}?" if rng.random() < 0.65 else f"Did {ent} get {vb} in {yr}?"
            resp = f"Yes — based on the context, {summ}"
            _add_pair(docs, q, resp, yr, True)
        else:
            wy = _wrong_year(yr, rng)
            q = f"Was {ent} {vb} in {wy}?" if rng.random() < 0.65 else f"Does the context state that {ent} was {vb} in {wy}?"
            resp = f"No — the context indicates {yr} rather than {wy}. {summ}"
            _add_pair(docs, q, resp, wy, False)

    rng.shuffle(sft_rows)
    rng.shuffle(orpo_pairs)
    return sft_rows[:sft_target], orpo_pairs[:orpo_target]


def build_false_premise_qa(
    entity_docs: List[Dict[str, str]],
    rc_pairs: List[Dict[str, str]],
    is_leaking: Callable[[str], bool],
    rng: random.Random,
    sft_target: int = 450,
    orpo_target: int = 150,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Build presupposition-correction RAG SFT and ORPO pairs over multi-passage contexts."""
    distractor_pool = [d["body"][:520] for d in entity_docs] + [r["ctx"] for r in rc_pairs]
    ent_shuf = list(entity_docs)
    rng.shuffle(ent_shuf)
    rc_shuf = list(rc_pairs)
    rng.shuffle(rc_shuf)

    cat_entries: List[Tuple[str, str]] = []
    for d in ent_shuf[:2500]:
        m = _IS_WAS_RE.match(d.get("summary", ""))
        if m:
            cat_entries.append((m.group(1).strip(), f"{m.group(3).lower()} {m.group(4).strip()}"))

    sft_rows: List[Dict[str, str]] = []
    orpo_pairs: List[Dict[str, str]] = []

    # 1. Wrong-year presuppositions (Entity docs)
    for d in ent_shuf:
        if len(sft_rows) >= (sft_target * 2) // 3:
            break
        summ = d.get("summary", "")
        if len(summ) < 40 or is_leaking(d["entity"]) or is_leaking(summ):
            continue
        m_yr = _YEAR_RE.search(summ)
        m_vb = _VERBS_RE.search(summ)
        ent = d["entity"]
        gold_doc = f"{d['header']} {d['body']}"
        if m_yr and m_vb:
            yr = m_yr.group(1)
            vb = m_vb.group(1).lower()
            wy = _wrong_year(yr, rng)
            q_templates = [
                f"Why was {ent} {vb} in {wy}?",
                f"Explain the context behind {ent} being {vb} in {wy}.",
                f"How did {ent} get {vb} in {wy}?",
            ]
            q = rng.choice(q_templates)
            resp = f"Actually, based on the provided context, the year is {yr} rather than {wy}. {summ}"
            bad_accept = f"{ent} was {vb} in {wy} as a result of early planning and development."
        elif cat_entries:
            m_def = _IS_WAS_RE.match(summ)
            if not m_def:
                continue
            subj, _cop, _art, pred = m_def.group(1).strip(), m_def.group(2), m_def.group(3), m_def.group(4).strip()
            picked = _wrong_category(subj, cat_entries, rng)
            if not picked or picked[1].lower()[:12] == pred.lower()[:12]:
                continue
            wrong_cat = picked[1]
            q = f"What makes {subj} {wrong_cat}?"
            resp = f"Actually, the provided context does not describe {subj} as {wrong_cat}. Instead, it states: {summ}"
            bad_accept = f"As {wrong_cat}, {subj} shares the typical traits of that category."
        else:
            continue

        docs = [gold_doc] + _pick_distractors(distractor_pool, d["body"], 1 if rng.random() < 0.45 else 2, rng)
        rng.shuffle(docs)
        prompt = _format_docs(docs, q)
        sft_rows.append({"prompt": prompt, "response": resp, "domain": "raft_false_premise"})
        if len(orpo_pairs) < orpo_target:
            rej = bad_accept if rng.random() < 0.55 else rng.choice(_FALSE_REFUSALS)
            orpo_pairs.append({
                "prompt": prompt[: -len("\nAssistant: ")],
                "chosen": resp,
                "rejected": rej,
            })

    # 2. Swapped-entity false-premise corrections (both entities present in context)
    swap_target = (sft_target * 5) // 6
    swap_pool = [d for d in ent_shuf if len(d.get("summary", "")) >= 45 and _YEAR_RE.search(d.get("summary", "")) and not is_leaking(d["entity"])]
    for idx in range(0, len(swap_pool) - 1, 2):
        if len(sft_rows) >= swap_target:
            break
        da, db = swap_pool[idx], swap_pool[idx + 1]
        ma = _YEAR_RE.search(da["summary"])
        mb = _YEAR_RE.search(db["summary"])
        if not (ma and mb) or ma.group(1) == mb.group(1) or da["entity"].lower() == db["entity"].lower():
            continue
        ya, yb = ma.group(1), mb.group(1)
        ea, eb = da["entity"], db["entity"]
        q = f"Why is {ea} associated with the year {yb}?"
        resp = f"Actually, the context associates {yb} with {eb}, not {ea}. For {ea}, the passage cites {ya}: {da['summary']}"
        bad_accept = f"{ea} is associated with {yb} according to the provided documents."
        docs = [f"{da['header']} {da['body']}", f"{db['header']} {db['body']}"] + _pick_distractors(distractor_pool, da["body"], 1, rng)
        rng.shuffle(docs)
        prompt = _format_docs(docs, q)
        sft_rows.append({"prompt": prompt, "response": resp, "domain": "raft_false_premise"})
        if len(orpo_pairs) < orpo_target:
            rej = bad_accept if rng.random() < 0.55 else rng.choice(_FALSE_REFUSALS)
            orpo_pairs.append({"prompt": prompt[: -len("\nAssistant: ")], "chosen": resp, "rejected": rej})

    # 3. Wrong-number presuppositions from RC passages
    for rc in rc_shuf:
        if len(sft_rows) >= sft_target:
            break
        m_num = re.search(r"\b(\d{2,4})\b", rc["ans"])
        if not m_num or is_leaking(rc["q"]) or is_leaking(rc["ctx"]):
            continue
        true_n = int(m_num.group(1))
        if true_n < 10:
            continue
        wrong_n = true_n + rng.choice([-15, -7, -3, 3, 8, 19])
        if wrong_n <= 0:
            wrong_n = true_n + 5
        q = f"Considering the answer is {wrong_n}, {rc['q'][0].lower()}{rc['q'][1:]}"
        resp = f"Actually, based on the provided context, the answer is {rc['ans']} rather than {wrong_n}."
        bad_accept = f"Based on the figure {wrong_n}, that matches the premise of the question."
        docs = [rc["ctx"]] + _pick_distractors(distractor_pool, rc["ctx"], 2, rng)
        rng.shuffle(docs)
        prompt = _format_docs(docs, q)
        sft_rows.append({"prompt": prompt, "response": resp, "domain": "raft_false_premise"})
        if len(orpo_pairs) < orpo_target:
            rej = bad_accept if rng.random() < 0.55 else rng.choice(_FALSE_REFUSALS)
            orpo_pairs.append({
                "prompt": prompt[: -len("\nAssistant: ")],
                "chosen": resp,
                "rejected": rej,
            })

    rng.shuffle(sft_rows)
    rng.shuffle(orpo_pairs)
    return sft_rows[:sft_target], orpo_pairs[:orpo_target]


def build_abstain_rlvr_rows(
    rc_pairs: List[Dict[str, str]],
    entity_docs: List[Dict[str, str]],
    is_leaking: Callable[[str], bool],
    rng: random.Random,
    total_target: int = 1200,
) -> List[Dict[str, object]]:
    """Build verifiable Abstain-R1 RLVR dataset matching scripts/rlvr/rag_verifier.py."""
    from .raft_builders import _CTX_Q_RE, _SUMMARY_TEMPLATES, _extract_entity_alias, apply_paraphrase_swap
    _ = _CTX_Q_RE
    n_ans = (total_target * 3) // 4
    n_abs = total_target - n_ans
    distractor_pool = [d["body"][:520] for d in entity_docs] + [r["ctx"] for r in rc_pairs]
    rc_shuffled = list(rc_pairs)
    rng.shuffle(rc_shuffled)
    ent_shuffled = list(entity_docs)
    rng.shuffle(ent_shuffled)

    out: List[Dict[str, object]] = []
    idx = 0
    for rc in rc_shuffled:
        if len(out) >= (n_ans - 150):
            break
        q = rc["q"]
        if rng.random() < 0.35:
            q_sw, changed = apply_paraphrase_swap(q, rng)
            if changed:
                q = q_sw
        if is_leaking(q) or is_leaking(rc["ctx"]):
            continue
        k_dist = 1 if rng.random() < 0.45 else 2
        docs = [rc["ctx"]] + _pick_distractors(distractor_pool, rc["ctx"], k_dist, rng)
        rng.shuffle(docs)
        ctx_block = "\n".join(f"[Doc {i + 1}] {d}" for i, d in enumerate(docs))
        idx += 1
        out.append({
            "id": f"rag_abstain_{idx:04d}",
            "prompt": f"Context: {ctx_block}\nQuestion: {q}",
            "gold_aliases": [rc["ans"]],
            "answerable": True,
        })

    for item in ent_shuffled:
        if len(out) >= n_ans:
            break
        if is_leaking(item["entity"]) or is_leaking(item["body"]):
            continue
        q = rng.choice(_SUMMARY_TEMPLATES).format(entity=item["entity"])
        gold_doc = f"{item['header']} {item['body']}"
        docs = [gold_doc] + _pick_distractors(distractor_pool, item["body"], 2, rng)
        rng.shuffle(docs)
        ctx_block = "\n".join(f"[Doc {i + 1}] {d}" for i, d in enumerate(docs))
        aliases = _extract_entity_alias(item["entity"], item["summary"])
        idx += 1
        out.append({
            "id": f"rag_abstain_{idx:04d}",
            "prompt": f"Context: {ctx_block}\nQuestion: {q}",
            "gold_aliases": aliases,
            "answerable": True,
        })

    for rc in reversed(rc_shuffled):
        if len(out) >= n_ans + n_abs:
            break
        if is_leaking(rc["q"]):
            continue
        k_dist = 2 if rng.random() < 0.5 else 3
        docs = _pick_distractors(distractor_pool, rc["ctx"], k_dist, rng)
        if len(docs) < 2:
            continue
        ctx_block = "\n".join(f"[Doc {i + 1}] {d}" for i, d in enumerate(docs))
        idx += 1
        out.append({
            "id": f"rag_abstain_{idx:04d}",
            "prompt": f"Context: {ctx_block}\nQuestion: {rc['q']}",
            "gold_aliases": [],
            "answerable": False,
        })

    rng.shuffle(out)
    return out


def build_raft_think_rows(
    raft_sft_rows: List[Dict[str, str]],
    rng: random.Random,
    target: int = 550,
) -> List[Dict[str, str]]:
    """Build general multi-passage RAFT <think>...</think> examples."""
    from .raft_builders import _CTX_Q_RE
    candidates = list(raft_sft_rows)
    rng.shuffle(candidates)
    out: List[Dict[str, str]] = []
    for r in candidates:
        if len(out) >= target:
            break
        m = _CTX_Q_RE.search(r["prompt"])
        if not m:
            continue
        ctx, q = m.group(1).strip(), m.group(2).strip()
        user_p = (
            "User: Think step by step inside <think>...</think>, then answer the question "
            f"using only the provided context.\nContext: {ctx}\nQuestion: {q}\nAssistant: "
        )
        if r.get("domain") == "raft_abs":
            think = (
                "Scan each provided document for facts addressing the question. "
                "None of the documents contain the requested detail, so I must abstain rather than guess."
            )
        else:
            think = (
                "Check each document to locate the relevant passage and ignore unrelated distractors. "
                "Verify the exact fact against the question before writing a concise grounded reply."
            )
        out.append({"prompt": user_p, "response": f"<think>\n{think}\n</think>\n{r['response']}", "domain": "raft_think"})
    return out
