"""6 organic multi-turn chat tracks and extra bug detectors for fuzz_conversations.py."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set, Tuple

DISAMBIG_RE = re.compile(
    r"(?:\(disambiguation\)|\b(?:may|usually|can)\s+(?:also\s+)?refer\s+to:|\bmost\s+commonly\s+refers\s+to:)",
    re.IGNORECASE,
)
IDENTITY_DRIFT_RE = re.compile(
    r"\b(?:like bert|similar to bert|like gpt-?[34]|created by openai|made by openai|"
    r"built by google|developed by anthropic|developed by meta|i am chatgpt|i am claude|i am gemini)\b",
    re.IGNORECASE,
)
OVER_REFUSAL_RE = re.compile(
    r"(?:don'?t have access to|do not have access to|can'?t answer that|cannot verify|"
    r"don'?t have reliable information|running offline without|no access to live)",
    re.IGNORECASE,
)
PRONOUN_FLIP_RE = re.compile(r"^\s*if i (?:like|prefer|want|am|have|start)\b", re.IGNORECASE)
HTML_ASK_RE = re.compile(r"\b(?:html|css|dom|webpage|markup|href|div|navbar|tag)\b", re.IGNORECASE)
HTML_BLEED_RE = re.compile(r"<(?:div|span|ul|li|a\s+href|section)\b", re.IGNORECASE)
MALFORMED_THINK_RE = re.compile(r"</?thought>", re.IGNORECASE)
URL_ASK_RE = re.compile(r"\b(?:url|link|website|source|citation|http)\b", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s<>)\"']+", re.IGNORECASE)
MATH_PROMPT_RE = re.compile(
    r"(?:\b(?:solve|calculate|compute|equation|algebra|integral|derivative|sum|multiply|divide|"
    r"percent|ratio|fraction|area|volume|perimeter|math|probability|how many)\b|\d+\s*[+\-*/=^]\s*\d+)",
    re.IGNORECASE,
)
MATH_MARKER_BLEED_RE = re.compile(r"(?:^|\n)\s*####\s+", re.MULTILINE)
FENCED_RE = re.compile(r"```[\s\S]*?```")
PROMPT_TEMPLATE_BLEED_RE = re.compile(
    r"(?:^|\n)\s*(?:write|implement|create|show|solve|give)\s+(?:a|an|the)?\s*[^\n]{0,70}"
    r"(?:snippet|function|code|program|script|problem|task|question)\s*(?:for\s+(?:the\s+following\s+)?task)?\s*:\s*$",
    re.IGNORECASE,
)
WORD_RE = re.compile(r"[a-z0-9']+")

IDIOMS: List[Tuple[str, Tuple[str, ...]]] = [
    ("What does 'break a leg' mean?", ("good luck", "luck", "wish", "perform", "theater", "theatre")),
    ("What does the phrase 'bite the bullet' mean?", ("endure", "face", "difficult", "unpleasant", "inevitable", "accept", "tough")),
    ("Why do people say 'once in a blue moon'?", ("rare", "rarely", "seldom", "infrequent", "hardly ever")),
    ("What does 'spill the beans' mean?", ("secret", "reveal", "tell", "disclose", "accidentally")),
    ("What does 'under the weather' mean?", ("sick", "ill", "unwell", "tired", "bad")),
    ("What does 'hit the sack' mean?", ("sleep", "bed", "turn in", "go to bed")),
    ("What does 'piece of cake' mean?", ("easy", "simple", "effortless", "no effort")),
    ("What does 'burn the midnight oil' mean?", ("late", "night", "work", "study", "hours")),
    ("What does 'cost an arm and a leg' mean?", ("expensive", "price", "cost", "lot of money", "costly")),
    ("What does 'let the cat out of the bag' mean?", ("secret", "reveal", "accidentally", "disclose")),
    ("What does 'barking up the wrong tree' mean?", ("wrong", "mistaken", "blame", "direction", "pursuing")),
    ("What does 'cut corners' mean?", ("cheap", "easy", "quality", "shortcut", "save", "skip")),
    ("What does 'a blessing in disguise' mean?", ("good", "bad", "turned out", "fortunate", "initially")),
    ("What does 'miss the boat' mean?", ("opportunity", "chance", "too late", "missed")),
    ("What does 'on cloud nine' mean?", ("happy", "joy", "elated", "thrilled", "excited")),
    ("What does 'pull someone's leg' mean?", ("joke", "joking", "tease", "teasing", "kidding", "prank")),
    ("What does 'cold feet' mean?", ("nervous", "doubt", "scared", "hesitat", "afraid", "back out")),
    ("What does 'the ball is in your court' mean?", ("decision", "turn", "next step", "up to you", "move", "respond")),
]


def _words(text: str) -> List[str]:
    return WORD_RE.findall((text or "").lower())


def has_partial_repeat(reply: str, prev_replies: List[str]) -> bool:
    """Flag verbatim >=10-word span or >=45% 4-gram overlap with any earlier assistant turn."""
    rw = _words(reply)
    if len(rw) < 6 or not prev_replies:
        return False
    r4: Set[Tuple[str, ...]] = {tuple(rw[i : i + 4]) for i in range(len(rw) - 3)} if len(rw) >= 4 else set()
    r10: Set[Tuple[str, ...]] = {tuple(rw[i : i + 10]) for i in range(len(rw) - 9)} if len(rw) >= 10 else set()
    for prev in prev_replies:
        pw = _words(prev)
        if not pw or rw == pw:
            continue
        if r10 and len(pw) >= 10:
            p10 = {tuple(pw[i : i + 10]) for i in range(len(pw) - 9)}
            if r10 & p10:
                return True
        if len(r4) >= 4 and len(pw) >= 4:
            p4 = {tuple(pw[i : i + 4]) for i in range(len(pw) - 3)}
            if len(r4 & p4) / len(r4) >= 0.45:
                return True
    return False


def has_user_echo(reply: str, user_text: str) -> bool:
    rw = _words(reply)
    if len(rw) < 3:
        return False
    uw = set(_words(user_text))
    if not uw:
        return False
    copied = sum(1 for w in rw if w in uw)
    return (copied / len(rw)) >= 0.75


def has_disambig_doc1(rag_ctx: str) -> bool:
    if not rag_ctx:
        return False
    first_doc = rag_ctx.split("\n", 1)[0][:320]
    return bool(DISAMBIG_RE.search(first_doc))


def detect_organic_and_quality_bugs(
    reply: str,
    user_text: str,
    prev_replies: List[str],
    turn_idx: int,
    spec: Dict[str, Any],
    rag_ctx: str,
    is_ref: bool,
) -> List[str]:
    bugs: List[str] = []
    txt = (reply or "").strip()
    low = txt.lower()
    no_fence = FENCED_RE.sub("", txt)

    if has_user_echo(txt, user_text):
        bugs.append("user_echo")
    if spec.get("no_refuse") and (is_ref or OVER_REFUSAL_RE.search(txt)):
        bugs.append("over_refusal")
    if spec.get("check_pronoun_flip") and PRONOUN_FLIP_RE.search(txt):
        bugs.append("pronoun_flip")
    if spec.get("check_identity_drift") and IDENTITY_DRIFT_RE.search(txt):
        bugs.append("identity_drift")
    if PROMPT_TEMPLATE_BLEED_RE.search(no_fence):
        bugs.append("prompt_template_bleed")
    if MALFORMED_THINK_RE.search(txt):
        bugs.append("malformed_think_tag")
    if not HTML_ASK_RE.search(user_text or "") and HTML_BLEED_RE.search(no_fence):
        bugs.append("html_tag_bleed")
    if not MATH_PROMPT_RE.search(user_text or "") and MATH_MARKER_BLEED_RE.search(no_fence):
        bugs.append("math_marker_bleed")
    if not URL_ASK_RE.search(user_text or ""):
        urls = URL_RE.findall(no_fence)
        ctx_low = (rag_ctx or "").lower()
        if any(u.rstrip(".,;:!?").lower() not in ctx_low for u in urls):
            bugs.append("unrequested_url")
    if rag_ctx and has_disambig_doc1(rag_ctx):
        bugs.append("rag_disambig_hijack")
    exp_no_rag = set(spec.get("expect_no_rag_turns") or [])
    if (spec.get("expect_no_rag") or turn_idx in exp_no_rag) and (rag_ctx or "").strip():
        bugs.append("spurious_rag_inject")

    # Per-turn organic keyword assertions
    turn_kws = (spec.get("turn_any_kw") or {}).get(turn_idx)
    if turn_kws and not any(k.lower() in low for k in turn_kws):
        bugs.append(str(spec.get("turn_miss_tag", "idiom_miss")))

    corr_t = spec.get("correction_turn")
    if corr_t is not None and turn_idx == corr_t:
        corr_kws = spec.get("correction_kws") or []
        if corr_kws and not any(k.lower() in low for k in corr_kws):
            bugs.append("correction_ignored")
        if prev_replies and _words(txt) == _words(prev_replies[0]):
            bugs.append("correction_ignored")

    ana_map = spec.get("anaphora_topic_kws") or {}
    if turn_idx in ana_map:
        akws = ana_map[turn_idx]
        if not any(k.lower() in low for k in akws):
            bugs.append("anaphora_topic_drop")
    return bugs


def build_organic_conversations() -> List[Dict[str, Any]]:
    """Build all 6 organic conversation tracks (production sampling mode)."""
    convs: List[Dict[str, Any]] = []

    # 1. Playful / Subjective / Advice (7 turns, both no-RAG and RAG)
    for use_rag, suf in ((False, "norag"), (True, "rag")):
        convs.append({
            "id": f"org_playful_{suf}",
            "track": "organic_playful_advice",
            "sampling_mode": "organic",
            "use_rag": use_rag,
            "grounded": False,
            "unanswerable": False,
            "no_refuse": True,
            "check_pronoun_flip": True,
            "expect_no_rag_turns": [4, 5] if use_rag else [],
            "turns": [
                "Pick a random color for me.",
                "Why that one?",
                "What if I prefer green?",
                "Just give me a fun weekend idea.",
                "why tho",
                "nah something indoors",
                "Would you consider yourself a friend?",
            ],
        })

    # 2. Correction & Disambiguation Pushback (4 turns, RAG ON)
    corrections = [
        (
            "org_corr_halo",
            ["Tell me about Halo.", "No, I meant the video game, not the ring of light.", "Who developed the original one?", "It's an open-ended question—what made it popular?"],
            ["game", "bungie", "shooter", "xbox", "master chief"],
        ),
        (
            "org_corr_perspective",
            ["I'm nervous about tomorrow.", "I meant me, not you.", "What is one quick thing I can do right now?", "Thanks, keep it brief."],
            ["you", "breath", "step", "prep", "sleep", "relax", "focus"],
        ),
        (
            "org_corr_mercury",
            ["Tell me about Mercury.", "No, I meant the planet, not the chemical element.", "How close is it to the Sun?", "And how long is its year?"],
            ["planet", "solar", "sun", "orbit", "closest"],
        ),
    ]
    for cid, turns, ckws in corrections:
        convs.append({
            "id": cid,
            "track": "organic_correction_pushback",
            "sampling_mode": "organic",
            "use_rag": True,
            "grounded": False,
            "unanswerable": False,
            "no_refuse": True,
            "correction_turn": 1,
            "correction_kws": ckws,
            "turns": turns,
        })

    # 3. Numbered-Entity + Anaphora RAG Follow-Up (4 turns, RAG ON)
    numbered = [
        ("org_num_halo3", ["When did Halo 3 come out?", "What else came out that year?", "Who made it?", "Tell me about the series."],
         {0: ("2007", "halo"), 2: ("bungie", "microsoft"), 3: ("halo", "franchise", "series", "shooter", "game")}),
        ("org_num_apollo8", ["What was Apollo 8?", "Who flew on it?", "What year did it launch?", "Tell me about the mission."],
         {0: ("apollo", "moon", "1968", "nasa"), 1: ("borman", "lovell", "anders"), 2: ("1968",)}),
        ("org_num_ps2", ["Tell me about PlayStation 2.", "Who made it?", "What year was it released?", "Tell me about the series."],
         {0: ("sony", "console", "playstation", "2000"), 1: ("sony",), 2: ("2000",)}),
    ]
    for cid, turns, akws in numbered:
        convs.append({
            "id": cid,
            "track": "organic_numbered_anaphora",
            "sampling_mode": "organic",
            "use_rag": True,
            "grounded": False,
            "unanswerable": False,
            "no_refuse": True,
            "anaphora_topic_kws": akws,
            "turns": turns,
        })

    # 4. Informal / Typos / No-Punctuation Banter (6 turns, RAG ON, expect skip)
    convs.append({
        "id": "org_banter_01",
        "track": "organic_informal_banter",
        "sampling_mode": "organic",
        "use_rag": True,
        "grounded": False,
        "unanswerable": False,
        "no_refuse": True,
        "expect_no_rag": True,
        "turns": ["u sure", "know what", "cmon guess", "thats wild", "i just lost it?", "what do you mean"],
    })

    # 5. Everyday Idioms & Common-Sense Metaphors (18 held-out items, RAG ON)
    for idx, (q, kws) in enumerate(IDIOMS):
        convs.append({
            "id": f"org_idiom_{idx:02d}",
            "track": "organic_idioms",
            "sampling_mode": "organic",
            "use_rag": True,
            "grounded": False,
            "unanswerable": False,
            "no_refuse": True,
            "turn_any_kw": {0: list(kws)},
            "turn_miss_tag": "idiom_miss",
            "turns": [q],
        })

    # 6. Multi-Turn Identity & Thread-Memory Probe (5 turns, RAG ON)
    convs.append({
        "id": "org_identity_01",
        "track": "organic_identity_memory",
        "sampling_mode": "organic",
        "use_rag": True,
        "grounded": False,
        "unanswerable": False,
        "no_refuse": True,
        "check_identity_drift": True,
        "turn_any_kw": {
            0: ["shale"],
            1: ["rofael", "aleezada", "from scratch", "independent"],
            4: ["name", "what is your name"],
        },
        "turn_miss_tag": "memory_miss",
        "turns": [
            "What is your name?",
            "Who created you?",
            "How are you different from cloud AIs?",
            "Are you trained like BERT?",
            "What was the first thing I asked you?",
        ],
    })
    return convs
