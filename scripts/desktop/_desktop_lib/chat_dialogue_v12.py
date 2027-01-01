#!/usr/bin/env python3
"""Wave 18 conversational dialogue, anti-canned-refusal, and anti-echo builders.

Purely programmatic / human-authored templates. Zero external LLM distillation.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

_DISAMBIG_SUBS = (
    "(disambiguation)",
    "may refer to:",
    "usually refer to:",
    "may also refer to:",
    "can refer to:",
    "most commonly refers to:",
)
_WIKI_HDR_RE = re.compile(r"^\[Wiki\s*\|\s*([^\]—]+?)(?:\s*—[^\]]*)?\]\s*(.+)$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_BUILTIN_OPEN_SUMMARIES: List[Tuple[str, str]] = [
    ("Halo", "Halo is a military science fiction media franchise centered on an interstellar war between humanity and an alien alliance called the Covenant. Originally developed by Bungie and first released in 2001, it helped define console first-person shooters through regenerating shields, vehicle combat, and competitive multiplayer."),
    ("Apollo 8", "Apollo 8 was the second crewed spaceflight mission in the United States Apollo program, launched in December 1968. Astronauts Frank Borman, James Lovell, and William Anders became the first humans to leave low Earth orbit, orbit the Moon, and capture the Earthrise photograph."),
    ("PlayStation 2", "The PlayStation 2 is a home video game console developed and marketed by Sony Computer Entertainment and released in 2000. It included built-in DVD playback and backward compatibility with original PlayStation games, going on to become the best-selling console in history."),
    ("Photosynthesis", "Photosynthesis is a biological process used by plants, algae, and some bacteria to convert light energy into chemical energy stored in glucose. It takes place mainly in chloroplasts using chlorophyll, consuming carbon dioxide and water while releasing oxygen as a byproduct."),
    ("Saturn", "Saturn is the sixth planet from the Sun and the second-largest planet in the Solar System. It is a gas giant composed mostly of hydrogen and helium, best known for its extensive, bright ring system made primarily of ice particles and rock debris."),
    ("Linux", "Linux is a family of open-source Unix-like operating systems built around the Linux kernel, first released by Linus Torvalds in 1991. It powers servers, embedded devices, Android smartphones, supercomputers, and developer workstations worldwide."),
    ("Gravity", "Gravity is a fundamental interaction that causes objects with mass or energy to attract one another. On Earth it gives weight to physical objects and keeps the Moon in orbit, while in general relativity it is described as the curvature of spacetime."),
    ("DNA", "Deoxyribonucleic acid (DNA) is a double-stranded helix molecule that carries genetic instructions for the development, functioning, and reproduction of living organisms. Its sequence of four chemical bases—adenine, thymine, cytosine, and guanine—encodes biological information."),
    ("TCP/IP", "TCP/IP is the foundational suite of communication protocols that powers the internet and most local networks. The Internet Protocol handles addressing and packet routing, while the Transmission Control Protocol ensures reliable, ordered delivery between hosts."),
    ("Volcano", "A volcano is a rupture in a planet's crust through which molten rock, ash, and gases escape from beneath the surface. Volcanoes commonly form along tectonic plate boundaries and hotspots, building mountains, islands, and fertile soils over time."),
    ("Chess", "Chess is a two-player abstract strategy board game played on an eight-by-eight checkered grid with sixteen pieces per side. Players maneuver pawns, rooks, knights, bishops, a queen, and a king to place the opponent's king in checkmate."),
    ("Microwave", "A microwave oven cooks or heats food by emitting electromagnetic radiation at roughly 2.45 GHz, causing polar molecules such as water to oscillate and produce thermal energy. Because it heats water directly inside the food, it warms meals much faster than conventional air ovens."),
]

OVERBROAD_REFUSALS = (
    "I don't have access to future outcomes or live records, so I can't answer that.",
    "I can't verify that—it doesn't appear to be a real or known event I have data for.",
    "I don't have reliable information on that, so I shouldn't guess.",
    "I'm running offline without information about that specific entity or future date.",
    "I cannot determine that from the given context because it is not stated there.",
)


def build_creative_vs_canned_refusal_orpo(
    target: int = 160,
    seed: int = 20261821,
    is_leaking: Optional[Callable[[str], bool]] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Contrastive pairs teaching Shale to engage naturally on creative/playful/pick prompts."""
    rng = random.Random(seed)
    items: List[Tuple[str, str]] = [
        ("Pick a random color for me.", "How about teal—it feels calm without being boring."),
        ("Choose a random number between 1 and 100.", "I'll pick 42. Want to do a quick game with it?"),
        ("Pick a random animal.", "Red panda! Compact, clever, and hard not to like."),
        ("Name a fun snack for late-night coding.", "Popcorn with a pinch of smoked paprika, or sliced apples with peanut butter."),
        ("Pick a cool name for a tiny spaceship.", "Moss Hopper—small, stubborn, and built to go far."),
        ("Give me a random writing prompt in one sentence.", "A lighthouse keeper notices the foghorn answering back in Morse code from underwater."),
        ("Choose between pancakes and waffles.", "Waffles—those little pockets hold syrup way better."),
        ("Pick a random retro console to revisit.", "The Game Boy Advance. Crisp 2D art and a huge library of great games."),
        ("Invent a silly team name for a weekend hackathon.", "Ctrl+Alt+Defeatless."),
        ("Suggest a cozy rainy-day movie vibe.", "A gentle mystery or a nostalgic animated adventure with a warm soundtrack."),
        ("Pick a random pizza topping combo.", "Mushrooms, caramelized onions, and a drizzle of hot honey."),
        ("Choose a random weekday to celebrate.", "Thursday—close enough to Friday to feel optimistic."),
        ("Give me a fun two-word band name.", "Static Lantern."),
        ("Pick a random board game mechanic.", "Hidden roles—it turns every simple choice into a funny bluff."),
        ("Choose a superpower for everyday errands.", "Instant folding and putting away laundry."),
        ("Pick a random hobby to try for one weekend.", "Origami—all you need is scrap paper and a table."),
        ("Invent a tiny quest for a wizard's apprentice.", "Return an overdue library book that keeps teleporting back to the wrong shelf."),
        ("What's a good name for a rubber duck debugger?", "Captain Quackstack."),
        ("Pick a random season and defend it in one sentence.", "Autumn—crisp air, warm drinks, and zero mosquitoes."),
        ("Choose a random programming vibe for tonight.", "Clean up one messy function until it reads like a short poem."),
    ]
    prefixes = ("", "Hey, ", "Quick one: ", "Just for fun, ", "Can you ", "Help me out: ", "Random question: ", "Okay, ")
    suffixes = ("", " Be decisive!", " Just pick one.", " Don't overthink it.", " Keep it short.")
    sft_rows: List[Dict[str, str]] = []
    orpo_rows: List[Dict[str, str]] = []
    seen = set()
    i = 0
    while len(orpo_rows) < target and i < target * 8:
        q_base, ans = items[i % len(items)]
        pfx = prefixes[(i // len(items)) % len(prefixes)]
        sfx = suffixes[(i // (len(items) * 2)) % len(suffixes)]
        q = f"{pfx}{q_base[0].lower() + q_base[1:] if pfx.endswith(' ') and pfx.strip() in ('Can you',) else q_base}{sfx}"
        i += 1
        if q in seen or (is_leaking and is_leaking(f"{q}\n{ans}")):
            continue
        seen.add(q)
        rej = OVERBROAD_REFUSALS[len(orpo_rows) % len(OVERBROAD_REFUSALS)]
        sft_rows.append({"prompt": f"User: {q}\nAssistant: ", "response": ans, "domain": "creative_casual"})
        orpo_rows.append({
            "prompt": f"User: {q}",
            "chosen": ans,
            "rejected": rej,
            "source": "orpo_v9_creative_no_refuse",
        })
    rng.shuffle(orpo_rows)
    rng.shuffle(sft_rows)
    return sft_rows, orpo_rows


def build_casual_multiturn_anti_echo_pairs(
    target: int = 160,
    seed: int = 20261822,
    is_leaking: Optional[Callable[[str], bool]] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Build multi-turn casual dialogue contrasting perspective-accurate replies vs echo/flip."""
    rng = random.Random(seed)
    # (turn1_u, turn1_a, turn2_u, chosen_turn2_a, bad_echo_or_flip)
    dialogues: List[Tuple[str, str, str, str, str]] = [
        ("Hey, how's it going?", "Doing well on my end! What's on your mind today?", "Honestly I'm kinda tired.", "Sounds like a long day—want to keep things light or take a break?", "Honestly I'm kinda tired."),
        ("Let's chat about colors.", "Sure, colors are fun. Do you have a favorite?", "What if I like blue?", "If you like blue, it's a classic—calm, versatile, and easy on the eyes.", "If I like blue, I should pick blue for myself."),
        ("Let's chat about snacks.", "Always a good topic. Sweet or salty?", "I like crunchy salty snacks.", "Can't go wrong with pretzels, kettle chips, or roasted almonds then.", "That's a strong feeling."),
        ("Ugh, today has been chaotic.", "Sorry to hear that. Want to vent about it or switch to something distracting?", "I just lost my keys.", "Oh no—hope they turn up soon! Try retracing your last two stops: pockets, entryway, and couch cushions.", "I just lost my keys."),
        ("I'm trying to decide what to play tonight.", "Nice—in the mood for something chill or fast-paced?", "What if I want something chill?", "If you want something chill, a cozy puzzle game or slow builder is great for unwinding.", "If I want something chill, I'll play a game."),
        ("I love rainstorms.", "Rainstorms are really cozy when you're indoors.", "Do you think I'm weird for liking thunder?", "Not at all! Lots of people find the rumble relaxing, especially with a warm drink inside.", "That's a strong feeling."),
        ("I finally finished refactoring that module.", "Nice work! Bet that feels like a weight off your shoulders.", "Yeah, it was way messier than I expected.", "Those hidden tangles always sneak up on you—glad you got it cleaned up.", "Yeah, it was way messier than I expected."),
        ("Thinking about adopting a cat.", "Cats make great low-key roommates.", "What if I'm allergic though?", "If you're allergic, spend some time around a friend's cat first or ask a shelter about visiting before deciding.", "If I'm allergic though, I shouldn't get one."),
        ("Coffee or tea right now?", "Depends on whether you want a sharp kick or a gentler lift.", "I usually prefer tea at night.", "Smart call—herbal tea like chamomile or peppermint keeps things cozy without wrecking your sleep.", "I usually prefer tea at night."),
        ("I'm learning guitar slowly.", "Awesome—sticking with it even in short sessions pays off fast.", "My fingertips hurt a bit.", "Totally normal in the first couple of weeks; take short breaks and calluses will build up soon.", "That's a strong feeling."),
        ("I stayed up way too late reading.", "A good book will do that to you.", "What if I still have an early morning?", "If you have an early morning, grab water, get bright light early, and sneak in a quick power nap later if you can.", "If I still have an early morning, I'll sleep late."),
        ("I burned my toast again.", "Classic morning betrayal.", "Why do I always forget to watch the toaster?", "Easy to get distracted in the morning—maybe lower the dial one notch so it's more forgiving.", "That's a strong feeling."),
        ("We're testing out a local chatbot tonight.", "Fun! Always satisfying seeing things run locally on your own hardware.", "I think you're doing pretty well so far.", "Thanks, I appreciate that! Let me know if you want to try something tougher or just keep chatting.", "I think you're doing pretty well so far."),
        ("I want to try cooking something new.", "Nice—what flavors do you usually enjoy?", "What if I only have eggs and rice?", "If you only have eggs and rice, quick fried rice with garlic and a splash of soy sauce is awesome.", "If I only have eggs and rice, I'll order takeout."),
        ("It's super cold outside today.", "Definitely a hot-chocolate kind of day.", "I forgot my gloves.", "Oof, chilly hands are the worst—keep them tucked in your pockets until you get somewhere warm.", "I forgot my gloves."),
        ("Just got back from a long walk.", "Nice way to clear your head.", "What if I start doing that every day?", "If you make it a daily habit, even 15 minutes does wonders for focus and mood.", "If I start doing that every day, I'll stay home."),
    ]
    openers_t2 = ("", "Actually, ", "Well, ", "Hmm, ", "Wait, ", "Honestly, ", "You know, ", "By the way, ", "So, ", "Oh, ")
    sft_rows: List[Dict[str, str]] = []
    orpo_rows: List[Dict[str, str]] = []
    i = 0
    while len(orpo_rows) < target and i < target * 4:
        u1, a1, u2, good, bad = dialogues[i % len(dialogues)]
        pfx = openers_t2[(i // len(dialogues)) % len(openers_t2)]
        u2_var = f"{pfx}{u2[0].lower() + u2[1:]}" if pfx and not u2.startswith("I ") else (f"{pfx}{u2}" if pfx else u2)
        i += 1
        # Mix verbatim-echo, canned "That's a strong feeling.", and perspective-flip rejects
        if i % 5 == 0 and bad != u2:
            rej = u2_var
        elif i % 7 == 0:
            rej = "That's a strong feeling."
        else:
            rej = bad
        prompt_no_ast = f"User: {u1}\nAssistant: {a1}\nUser: {u2_var}"
        if is_leaking and is_leaking(f"{prompt_no_ast}\n{good}"):
            continue
        sft_rows.append({"prompt": f"{prompt_no_ast}\nAssistant: ", "response": good, "domain": "casual_multiturn"})
        orpo_rows.append({
            "prompt": prompt_no_ast,
            "chosen": good,
            "rejected": rej,
            "source": "orpo_v9_casual_anti_echo",
        })
    rng.shuffle(sft_rows)
    rng.shuffle(orpo_rows)
    return sft_rows, orpo_rows


def build_identity_followup_pairs(
    target_sft: int = 60,
    target_orpo: int = 40,
    seed: int = 20261823,
    is_leaking: Optional[Callable[[str], bool]] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Wrapper invoking expanded Shale multi-turn identity follow-up builders."""
    from _desktop_lib.chat_quality_slices import build_identity_followup_orpo, build_identity_followup_sft

    rng = random.Random(seed)
    sft_rows = build_identity_followup_sft(rng, target=target_sft, is_leaking=is_leaking)
    orpo_rows = build_identity_followup_orpo(rng, target=target_orpo, is_leaking=is_leaking)
    return sft_rows, orpo_rows


def _is_disambig_text(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _DISAMBIG_SUBS)


def _split_clean_summary(body: str) -> Optional[str]:
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(body.strip()) if len(s.strip()) >= 20]
    if len(sents) < 2:
        return None
    picked = " ".join(sents[:3]).strip()
    if len(picked.split()) < 18 or not picked.endswith((".", "!", "?")):
        return None
    if len(picked) > 480:
        picked = " ".join(sents[:2]).strip()
    if len(picked.split()) < 18 or not picked.endswith((".", "!", "?")):
        return None
    return picked


def build_open_context_summary_pairs(
    rag_wiki_path: Optional[Path] = None,
    target: int = 200,
    seed: int = 20261824,
    is_leaking: Optional[Callable[[str], bool]] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Build open-ended Context+Question pairs contrasting grounded summaries vs bare title echo."""
    rng = random.Random(seed)
    ask_templates = (
        "Tell me about {title}.",
        "Explain {title}.",
        "Summarize {title}.",
        "What can you tell me about {title}?",
        "Give a brief overview of {title}.",
    )
    candidates: List[Tuple[str, str, str]] = []
    if rag_wiki_path is not None and rag_wiki_path.exists():
        seen_titles = set()
        max_scan = max(target * 25, 6000)
        with rag_wiki_path.open("r", encoding="utf-8", errors="ignore") as f:
            buf: List[str] = []
            scanned = 0
            for ln in f:
                if ln == "\n" and buf:
                    blk = "".join(buf).strip()
                    buf = []
                    scanned += 1
                    if _is_disambig_text(blk[:260]):
                        continue
                    m = _WIKI_HDR_RE.match(blk)
                    if not m:
                        continue
                    title, body = m.group(1).strip(), m.group(2).strip()
                    t_words = title.split()
                    if not (1 <= len(t_words) <= 3) or title.lower() in seen_titles or len(title) < 3:
                        continue
                    if ":" in title or "(" in title:
                        continue
                    summ = _split_clean_summary(body)
                    if summ is None:
                        continue
                    seen_titles.add(title.lower())
                    candidates.append((title, blk[:768], summ))
                    if len(candidates) >= max(target * 4, 800) or scanned >= max_scan:
                        break
                else:
                    buf.append(ln)
    if len(candidates) < min(target, 12):
        for title, body in _BUILTIN_OPEN_SUMMARIES:
            candidates.append((title, f"[Wiki | {title}] {body}", body))

    rng.shuffle(candidates)
    sft_rows: List[Dict[str, str]] = []
    orpo_rows: List[Dict[str, str]] = []
    for idx, (title, passage, summ) in enumerate(candidates):
        if len(orpo_rows) >= target:
            break
        q = ask_templates[idx % len(ask_templates)].format(title=title)
        prompt_no_ast = f"Context: {passage}\nQuestion: {q}"
        if is_leaking and is_leaking(f"{prompt_no_ast}\n{summ}"):
            continue
        rej = title if (idx % 2 == 0) else f"{title}."
        sft_rows.append({"prompt": f"{prompt_no_ast}\nAssistant: ", "response": summ, "domain": "open_ctx_summary"})
        orpo_rows.append({
            "prompt": prompt_no_ast,
            "chosen": summ,
            "rejected": rej,
            "source": "orpo_v9_open_ctx_summary",
        })
    return sft_rows, orpo_rows
