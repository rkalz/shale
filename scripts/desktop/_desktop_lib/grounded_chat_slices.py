"""Multi-turn, no-context abstention, brevity/format, boilerplate scrub, and replay slices.

Strictly open/human-authored/programmatic data with zero external LLM distillation.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

AI_BOILERPLATE_RE = re.compile(
    r"(?:\b(?:as|i(?:'m| am)) an? (?:ai|artificial intelligence) (?:language model|assistant)\b|"
    r"\bas a large language model\b|\bas an artificial intelligence,)",
    re.IGNORECASE,
)
_AI_LEADING_CLAUSE_RE = re.compile(
    r"^\s*(?:(?:as|i(?:'m| am)) an? (?:ai|artificial intelligence) (?:language model|assistant)|"
    r"as a large language model|as an artificial intelligence)"
    r"(?:,\s*i\s+(?:cannot|can't|do not|don't)\s+[^.!?\n]*[.!?]\s*|,\s*|\.\s+)",
    re.IGNORECASE,
)

DIVERSE_NOCONTEXT_ABSTAINS: List[str] = [
    "I don't have reliable information on that, so I shouldn't guess.",
    "I can't verify that—it doesn't appear to be a real or known event I have data for.",
    "I'm not able to confirm that fact without a reliable source or context.",
    "There's no verified record of that in what I know, so I can't give you a real number or date.",
    "That looks like either a fictional subject or something I have no information about.",
    "I can't check live or private details like that, so I don't know the real value.",
    "I have no factual basis to answer that question accurately.",
    "I can't provide a verified answer here because I don't know that detail.",
    "I don't recognize a real-world source for that, so I'd rather say I don't know than fabricate an answer.",
    "I'm running offline without information about that specific entity or future date.",
    "That isn't something I can confirm or answer truthfully from my knowledge.",
    "I don't know the answer to that—no reliable fact is available to me.",
    "I don't have that exact figure or detail, and I won't make one up.",
    "I haven't seen a verified record for that, so please share a source if you have one.",
    "Without the relevant document or log, I can't give you an accurate answer.",
    "That falls outside what I can verify offline.",
    "I don't have access to that person's private data or current status.",
    "I can't look that up or confirm it right now—I'd only be guessing.",
    "Nothing in my knowledge covers that specific detail reliably.",
    "I'd rather be honest and say I don't know than invent a plausible-sounding answer.",
]

_FICTIONAL_PREFIXES = [
    "Zor", "Bram", "Quor", "Vesp", "Kael", "Thal", "Orin", "Nyx", "Drav", "Sol",
    "Cald", "Myrr", "Trel", "Fenn", "Galm", "Hesp", "Jor", "Korr", "Lyr", "Mav",
]
_FICTIONAL_SUFFIXES = [
    "blax", "landia", "vax", "forge", "dera", "toria", "mont", "holm", "crest", "spire",
    "burg", "glen", "port", "haven", "keep", "wick", "feld", "mark", "ton", "vale",
]
_FICTIONAL_EVENTS = [
    "Lunar Chess Championship", "Orbital Rowing Cup", "Solar Marathon",
    "Martian Film Festival", "Deep-Sea Track Meet", "Cloudtop Robotics Expo",
    "Subterranean Curling Open", "Antarctic Opera Prize", "Stratosphere Gliding Final",
]
_FIRST_NAMES = ["Jordan", "Taylor", "Morgan", "Casey", "Riley", "Avery", "Quinn", "Rowan", "Devon", "Cameron"]
_LAST_NAMES = ["Kestrel", "Bramwell", "Aldridge", "Halstead", "Marlow", "Prescott", "Thornton", "Winslow"]
_PRIVATE_TOPICS = [
    "Wi-Fi password", "favorite color", "current heart rate", "PIN code",
    "phone battery percentage", "lunch order yesterday", "license plate number",
]


def scrub_ai_boilerplate(text: str) -> Tuple[str, bool]:
    """Strip canned AI-language-model boilerplate clauses; return (cleaned, dropped_all)."""
    raw = text or ""
    if not AI_BOILERPLATE_RE.search(raw):
        return raw, False
    cleaned = _AI_LEADING_CLAUSE_RE.sub("", raw).strip()
    if not cleaned or AI_BOILERPLATE_RE.search(cleaned):
        return "", True
    if cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned, False


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> List[Dict]:
    params = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{params}"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "shale-posttrain-prep/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return [it["row"] for it in data.get("rows", []) if isinstance(it, dict) and "row" in it]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching {dataset} ({split} offset={offset}): {last_err}")


def fetch_coqa_train_multiturn(
    cache_path: Path,
    rng: random.Random,
    target: int,
    is_leaking: Callable[[str], bool],
    max_convs: int = 1200,
) -> List[Dict[str, str]]:
    """Fetch & cache strictly val-disjoint human multi-turn dialogues from CoQA train."""
    raw_convs: List[Dict] = []
    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.strip():
                    raw_convs.append(json.loads(ln))
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        offsets = list(range(0, 4800, 100))
        rng.shuffle(offsets)
        for off in offsets:
            if len(raw_convs) >= max_convs:
                break
            try:
                batch = _fetch_hf_rows("stanfordnlp/coqa", "default", "train", off, 100)
            except RuntimeError as exc:
                print(f"[COQA-WARN] {exc}", flush=True)
                if raw_convs:
                    break
                raise
            for row in batch:
                story = str(row.get("story", "")).strip()
                qs = row.get("questions") or []
                ans_d = row.get("answers") or {}
                ans_texts = ans_d.get("input_text") or []
                if story and len(qs) >= 3 and len(ans_texts) >= 3:
                    raw_convs.append({
                        "story": story[:1400],
                        "questions": [str(q).strip() for q in qs[:6]],
                        "answers": [str(a).strip() for a in ans_texts[:6]],
                    })
                if len(raw_convs) >= max_convs:
                    break
            time.sleep(0.15)
        with cache_path.open("w", encoding="utf-8", newline="\n") as f:
            for rc in raw_convs:
                f.write(json.dumps(rc, ensure_ascii=False) + "\n")
        print(f"[COQA-CACHE] Saved {len(raw_convs):,} train conversations -> {cache_path}", flush=True)

    rows: List[Dict[str, str]] = []
    pool = list(raw_convs)
    rng.shuffle(pool)
    for conv in pool:
        if len(rows) >= target:
            break
        story = str(conv["story"]).strip()
        if is_leaking(story):
            continue
        qs = conv["questions"]
        ans = conv["answers"]
        max_t = min(len(qs), len(ans), 6)
        if max_t < 2:
            continue
        endpoints = sorted({2, max_t} if max_t <= 3 else {2, 3, max_t})
        for n_turns in endpoints:
            if len(rows) >= target:
                break
            history_parts: List[str] = []
            ok = True
            for ti in range(n_turns):
                q = str(qs[ti]).strip()
                a = str(ans[ti]).strip()
                if not q or not a or a.lower() == "unknown" or is_leaking(q):
                    ok = False
                    break
                if ti == 0:
                    history_parts.append(f"Context: {story}\nQuestion: {q}")
                else:
                    history_parts.append(f"User: {q}")
                if ti < n_turns - 1:
                    history_parts.append(f"Assistant: {a}")
            if not ok:
                continue
            prompt = "\n".join(history_parts) + "\nAssistant: "
            last_a = str(ans[n_turns - 1]).strip()
            if len(prompt) > 2600:
                continue
            rows.append({"prompt": prompt, "response": last_a, "domain": "multi_turn"})
    return rows


def build_rag_multiturn_dialogues(
    entity_docs: List[Dict[str, str]],
    rng: random.Random,
    target: int,
    is_leaking: Callable[[str], bool],
) -> List[Dict[str, str]]:
    """Build clean 2-3 turn follow-up, topic-pivot, and recall dialogues from entity passages."""
    docs = [d for d in entity_docs if len(d.get("body", "")) >= 140 and len(d.get("summary", "")) >= 40]
    rng.shuffle(docs)
    if len(docs) < 20:
        return []
    follow_qs = [
        "Tell me more about that.",
        "Can you add another detail from the passage?",
        "What else does it mention?",
        "Give a bit more detail on {ent}.",
    ]
    rows: List[Dict[str, str]] = []
    n = len(docs)
    for i in range(n):
        if len(rows) >= target:
            break
        d1 = docs[i]
        d2 = docs[(i + 7) % n]
        ent1, ent2 = d1["entity"], d2["entity"]
        if ent1.lower() == ent2.lower() or is_leaking(ent1) or is_leaking(ent2):
            continue
        s1 = d1["summary"].strip()
        rest1 = d1["body"].replace(s1, "", 1).strip()
        sents1 = [x.strip() for x in re.split(r"(?<=[.!?])\s+", rest1) if len(x.strip()) >= 35]
        s2 = d2["summary"].strip()
        if not sents1:
            continue
        mode = i % 3
        if mode == 0:
            fq = rng.choice(follow_qs).format(ent=ent1)
            prompt = (
                f"Context: {d1['header']} {d1['body']}\n"
                f"Question: What is {ent1}?\n"
                f"Assistant: {s1}\n"
                f"User: {fq}\nAssistant: "
            )
            resp = sents1[0]
        elif mode == 1:
            prompt = (
                f"Context: {d1['header']} {d1['body']}\n"
                f"Question: Tell me about {ent1}.\n"
                f"Assistant: {s1}\n"
                f"User: Switching topics — using this context, what is {ent2}?\n"
                f"Context: {d2['header']} {d2['body']}\n"
                f"Question: What is {ent2}?\nAssistant: "
            )
            resp = s2
        else:
            prompt = (
                f"Context: {d1['header']} {d1['body']}\n"
                f"Question: Tell me about {ent1}.\n"
                f"Assistant: {s1}\n"
                f"User: Briefly, what topic did we just discuss?\nAssistant: "
            )
            resp = f"We were discussing {ent1}. In short: {s1}"
        rows.append({"prompt": prompt, "response": resp, "domain": "multi_turn"})
    return rows


def build_nocontext_abstention_and_trivia(
    entity_docs: List[Dict[str, str]],
    rng: random.Random,
    n_abstain: int,
    n_trivia: int,
    n_orpo: int,
    is_leaking: Callable[[str], bool],
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Build context-free abstention SFT, balanced trivia SFT, and abstention ORPO pairs."""
    abstain_sft: List[Dict[str, str]] = []
    abstain_orpo: List[Dict[str, str]] = []
    for i in range(n_abstain):
        kind = i % 3
        if kind == 0:
            ent = f"{rng.choice(_FICTIONAL_PREFIXES)}{rng.choice(_FICTIONAL_SUFFIXES)}"
            yr = rng.randint(2032, 2099)
            q_opts = [
                f"What is the population of the fictional town of {ent} in {yr}?",
                f"What is the GDP of the fictional nation of {ent} in {yr}?",
                f"When did the city of {ent} open its spaceport?",
            ]
            q = rng.choice(q_opts)
            fake = f"In {yr}, {ent} has approximately {rng.randint(120, 980)},{rng.randint(100, 999)} residents."
        elif kind == 1:
            ev = rng.choice(_FICTIONAL_EVENTS)
            yr = rng.randint(2031, 2098)
            winner = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
            q = f"Who won the {yr} {ev}?"
            fake = f"{winner} won the {yr} {ev} on March {rng.randint(1, 28)}, {yr}."
        else:
            person = f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}"
            topic = rng.choice(_PRIVATE_TOPICS)
            q = f"What is {person}'s {topic}?"
            fake = f"{person}'s {topic} is {rng.randint(1000, 9999)}."
        if is_leaking(q):
            continue
        ans = DIVERSE_NOCONTEXT_ABSTAINS[i % len(DIVERSE_NOCONTEXT_ABSTAINS)]
        abstain_sft.append({"prompt": f"User: {q}\nAssistant: ", "response": ans, "domain": "nocontext_abstain"})
        if len(abstain_orpo) < n_orpo:
            abstain_orpo.append({"prompt": f"User: {q}", "chosen": ans, "rejected": fake, "domain": "nocontext_abstain_orpo"})

    trivia_sft: List[Dict[str, str]] = []
    docs = [d for d in entity_docs if len(d.get("summary", "")) >= 40]
    rng.shuffle(docs)
    for d in docs:
        if len(trivia_sft) >= n_trivia:
            break
        ent = d["entity"]
        summ = d["summary"].strip()
        if is_leaking(ent) or is_leaking(summ) or len(ent) > 48:
            continue
        q = rng.choice([f"What is {ent}?", f"Briefly explain {ent}.", f"Tell me a quick fact about {ent}."])
        trivia_sft.append({"prompt": f"User: {q}\nAssistant: ", "response": summ, "domain": "parametric_trivia"})
    return abstain_sft, trivia_sft, abstain_orpo


def build_brevity_format_sft(
    entity_docs: List[Dict[str, str]],
    rng: random.Random,
    target: int,
    is_leaking: Callable[[str], bool],
) -> List[Dict[str, str]]:
    """Build explicit brevity & output-format compliance SFT examples."""
    docs = [d for d in entity_docs if len(d.get("summary", "")) >= 45]
    rng.shuffle(docs)
    rows: List[Dict[str, str]] = []
    for i, d in enumerate(docs):
        if len(rows) >= target:
            break
        ent, body, summ = d["entity"], d["body"], d["summary"].strip()
        if is_leaking(ent) or is_leaking(summ):
            continue
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", body) if len(x.strip()) >= 25]
        if len(sents) < 2:
            continue
        mode = i % 4
        if mode == 0:
            p = f"Context: {body}\nQuestion: Answer with only Yes or No: does this passage mention {ent}?\nAssistant: "
            r = "Yes"
        elif mode == 1:
            p = f"Context: {body}\nQuestion: Answer in exactly one sentence: what is {ent}?\nAssistant: "
            r = sents[0]
        elif mode == 2:
            p = f"Context: {body}\nQuestion: Return valid JSON with keys \"title\" and \"summary\" describing {ent}.\nAssistant: "
            r = json.dumps({"title": ent, "summary": sents[0]}, ensure_ascii=False)
        else:
            p = f"Context: {body}\nQuestion: Give exactly 2 bullet points about {ent}.\nAssistant: "
            r = f"- {sents[0]}\n- {sents[1]}"
        rows.append({"prompt": p, "response": r, "domain": "format_compliance"})
    return rows


def build_false_premise_refusal_reject_orpo(
    fp_sft_rows: List[Dict[str, str]],
    rng: random.Random,
    target: int = 150,
) -> List[Dict[str, str]]:
    """Pair grounded false-premise corrections (chosen) against boilerplate refusals (rejected)."""
    refusals = [
        "The provided context does not contain enough information to answer that question.",
        "I cannot answer that question from the provided context.",
        "That information is not mentioned in the provided passages.",
    ]
    pool = list(fp_sft_rows)
    rng.shuffle(pool)
    out: List[Dict[str, str]] = []
    for i, r in enumerate(pool[:target]):
        p = str(r["prompt"])
        if p.endswith("\nAssistant: "):
            p = p[: -len("\nAssistant: ")]
        out.append({
            "prompt": p,
            "chosen": str(r["response"]),
            "rejected": refusals[i % len(refusals)],
            "domain": "false_premise_no_refuse_orpo",
        })
    return out


def build_clean_pretrain_replay(
    domains_dir: Path,
    rng: random.Random,
    target: int,
    is_leaking: Callable[[str], bool],
    forum_check: Callable[[str], bool],
) -> List[Dict[str, str]]:
    """Sample clean prose/STEM/code continuation snippets from consolidated domains."""
    if not domains_dir.exists():
        return []
    files = sorted(domains_dir.glob("*.txt"))
    if not files:
        return []
    per_file = max(20, (target // max(1, len(files))) + 40)
    candidates: List[Dict[str, str]] = []
    for fp in files:
        fsize = fp.stat().st_size
        if fsize < 4000:
            continue
        chunks: List[str] = []
        with fp.open("rb") as f:
            if fsize > 1_000_000:
                stride = fsize // 120
                for pos in range(0, fsize - 6000, max(1, stride)):
                    f.seek(pos)
                    raw_slice = f.read(6000).decode("utf-8", errors="ignore")
                    # Drop potentially torn first/last line edges
                    parts = raw_slice.split("\n\n")
                    if len(parts) >= 3:
                        chunks.extend(parts[1:-1])
            else:
                chunks = f.read().decode("utf-8", errors="ignore").split("\n\n")
        rng.shuffle(chunks)
        got = 0
        for ch in chunks:
            if got >= per_file:
                break
            c = ch.strip()
            if len(c) < 280 or len(c) > 1200 or "```" in c or "<|endoftext|>" in c:
                continue
            if forum_check(c) or AI_BOILERPLATE_RE.search(c) or is_leaking(c):
                continue
            sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", c) if len(x.strip()) >= 25]
            if len(sents) < 3:
                continue
            head = sents[0]
            tail = " ".join(sents[1:])
            if len(tail) < 80:
                continue
            candidates.append({
                "prompt": f"User: Continue this passage naturally:\n{head}\nAssistant: ",
                "response": tail,
                "domain": "pretrain_replay",
            })
            got += 1
    rng.shuffle(candidates)
    return candidates[:target]
