#!/usr/bin/env python3
"""Wave 18 general/open-ended <think>...</think> + HTML/tag-cleanliness builders.

Purely human-authored templates. Zero external LLM distillation.
Covers items 16b (general/advice Think Mode) and 17 (no </thought>, raw HTML, or fake URLs).
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Tuple

THINK_PREFIXES = (
    "Think step by step inside <think>...</think>, then give a clear final answer.\n\n",
    "Reason briefly in <think>...</think> before answering.\n\n",
    "Use a short <think>...</think> block to weigh the options, then answer clearly.\n\n",
    "",
)

_GENERAL_THINK_ITEMS: List[Tuple[str, str, str]] = [
    ("Should I study late at night or wake up early before an exam?",
     "Memory consolidation depends heavily on sleep. Cramming late hurts recall and focus the next morning, whereas a lighter evening review followed by sleep and a short morning recap keeps alertness high.",
     "Go to bed on time and wake up slightly earlier for a calm review. Sleep locks in what you already studied, so a rested brain outperforms late-night cramming."),
    ("How can I make a rainy weekend feel fun without spending money?",
     "Low-cost indoor activities work best when they feel intentional rather than just scrolling. Good buckets: creative (baking, sketching, rearranging a room), cozy (movie marathon, reading, board games), and productive-fun (learning a new recipe or cleaning up a small project).",
     "Pick one cozy centerpiece—like a movie marathon or cooking something new from pantry staples—and pair it with a small creative task like sketching, puzzles, or reorganizing a favorite shelf."),
    ("I keep forgetting where I put my keys at home. What's the simplest fix?",
     "Memory tips fail when they depend on willpower. A physical habit tied to the doorway works automatically: one visible tray or hook right where you walk in, plus a bright keychain or tag so keys stand out.",
     "Put a small bowl or hook right next to the front door and drop your keys there every single time before taking off your shoes. Adding a bright keychain makes them harder to overlook too."),
    ("How do I choose between learning Python or JavaScript first?",
     "Both are beginner-friendly and widely used. Python shines for scripting, automation, data analysis, and quick experiments because of its clean syntax. JavaScript is unmatched if you want to build interactive websites right inside the browser.",
     "Start with Python if you want automation, data, or general scripting with minimal syntax friction. Pick JavaScript if building interactive web pages or browser apps excites you most."),
    ("My desk feels cluttered and distracting. Where should I start?",
     "A full overhaul feels overwhelming, so start by clearing everything that doesn't belong on a desk at all—dishes, trash, random mail. Then keep only daily tools within arm's reach and move extras into a drawer or box.",
     "Do a five-minute triage first: remove trash and dishes, put non-desk items back where they belong, and leave only the tools you use every day on the surface. A quick wipe-down seals the reset."),
    ("What's a practical way to stay consistent with a new exercise habit?",
     "Ambition makes people quit in week two. Lowering the starting bar builds identity and momentum first—15 minutes three times a week beats an exhausting daily plan you abandon after four days.",
     "Shrink the habit until it feels almost too easy—like a 15-minute walk or short bodyweight routine on fixed days. Consistency beats intensity early on, and you can always scale up later."),
    ("How do I decide whether to repair an old laptop or buy a new one?",
     "Compare repair cost against remaining useful life. If a single cheap fix (battery, SSD, RAM) solves the problem and the CPU still meets your needs, repair usually wins. If the motherboard/screen costs over half of a modern replacement, upgrade.",
     "Repair it if a modest fix like a new battery or SSD gives you two more good years. Consider replacing it when repairs approach half the price of a comparable new machine or the hardware slows your daily work."),
    ("How should I structure a short thank-you note after an interview?",
     "A strong thank-you note is concise (3–5 sentences), mentions one specific topic from the conversation so it doesn't sound generic, reiterates interest, and avoids pushing too hard on timing.",
     "Keep it to four sentences: thank them for their time, reference one concrete topic you enjoyed discussing, briefly reaffirm why the role fits your skills, and close politely."),
    ("Is it better to batch errands into one trip or spread them out?",
     "Batching saves fuel, setup time, and mental context-switching when stops are close together. Spreading them out works better if you have fragile items, low energy, or unpredictable schedules.",
     "Batch nearby errands into a single loop when you have the energy—it saves travel time and mental overhead. Split them up only for bulky stops or perishable groceries."),
    ("My houseplant leaves are turning yellow. How do I figure out why?",
     "Overwatering is the most common culprit, causing soggy soil and root stress. Underwatering leaves soil bone-dry and crispy. Light or nutrient issues usually show slower, more uniform fading.",
     "Check the soil an inch down first: if it stays soggy, ease up on watering and check drainage; if it's bone-dry and brittle, soak it thoroughly. Once watering looks right, verify the plant gets enough indirect light."),
    ("What's a kind way to say no to a social invitation when I'm exhausted?",
     "Clear and warm beats a complicated excuse. Acknowledge the invite, state simply that you need to rest or pass this time, and optionally suggest catching up later if you genuinely want to.",
     "Try something warm and direct: \"Thanks so much for inviting me—I'm wiped out this week and need a quiet night to recharge, so I'll pass this time. Let's catch up soon!\""),
    ("How can I stop procrastinating on a big messy task?",
     "Procrastination usually comes from ambiguity rather than laziness. Defining a tiny concrete first step removes the friction of staring at the whole project.",
     "Break off one tiny, concrete 10-minute step—like opening the document and writing a rough outline—and give yourself permission to stop after that. Starting is usually the hardest part."),
    ("Should I take notes on paper or on a laptop during meetings?",
     "Laptops capture more verbatim detail and are searchable later. Paper reduces screen distraction and forces short paraphrasing, which often improves comprehension and follow-through.",
     "Use paper when you want fewer distractions and better focus on the discussion, then jot key action items digitally afterward. Use a laptop when fast, searchable capture matters most."),
    ("How do I brew better coffee at home without expensive gear?",
     "Water quality, fresh grinding, and ratio matter more than fancy machines. Consistent 1:15–1:16 coffee-to-water ratios with hot-but-not-boiling water instantly elevate even a basic drip brewer or French press.",
     "Focus on three basics: use fresh beans ground right before brewing, measure your ratio consistently (roughly 1 gram of coffee per 15–16 grams of water), and brew with water just off the boil."),
    ("How do I calm down quickly before giving a short presentation?",
     "Physical nerves respond fast to breathing and grounding. Slowing the exhale lowers heart rate, and practicing just the first 30 seconds removes the initial stumble fear.",
     "Take three slow breaths with a longer exhale than inhale, drop your shoulders, and rehearse just your opening two sentences once. Once you clear the first 30 seconds, momentum takes over."),
    ("What should I pack for a two-day weekend trip so I don't overpack?",
     "Two nights only need one re-wearable outer layer, two tops, one extra bottom, toiletries, chargers, and one comfortable pair of shoes plus whatever the main event requires.",
     "Stick to a small backpack: two outfits plus sleepwear, essentials/toiletries, chargers, and one versatile pair of shoes. If you're debating a \"just in case\" item you can easily buy locally, leave it out."),
    ("How can I debug a slow program without guessing randomly?",
     "Intuition often misses the real bottleneck. Measure first (timing blocks or profiling), isolate the single slowest path, fix or simplify it, and re-measure to confirm the speedup.",
     "Measure before changing code: time the major stages or run a profiler to find the actual hotspot, optimize just that section, and benchmark again so you know the fix helped."),
    ("Should I save in a high-yield account or pay down high-interest debt first?",
     "Compare the guaranteed return of eliminating interest against savings yield. A tiny emergency buffer prevents new debt, while any extra cash usually earns far more paying off high-interest balances than sitting in savings.",
     "Build a small starter emergency fund first so surprises don't force more borrowing, then direct extra money toward high-interest debt before adding aggressively to savings."),
    ("What's a good way to remember names when meeting several people at once?",
     "Names slip because attention is split during introductions. Repeating the name once in conversation and linking it to a subtle detail or context locks it in much better.",
     "Use the person's name naturally once right after meeting them (\"Nice to meet you, Maya!\") and quietly connect it to one detail from what you talked about."),
    ("How do I explain a technical topic to someone who isn't technical?",
     "Jargon loses the listener before the idea lands. Start with why it matters using a familiar everyday analogy, keep one core mental model, and only add technical terms if they ask.",
     "Lead with the real-world purpose and a single everyday analogy, skip acronyms at first, and pause to check what they'd like to dig deeper into."),
    ("When cooking for friends with mixed dietary needs, what's the easiest menu?",
     "Modular build-your-own meals prevent cooking three separate dinners. Taco bowls, grain bowls, or pasta with separate sauces let everyone customize safely.",
     "Go build-your-own—like taco bowls or baked potatoes with toppings on the side. Everyone gets a complete meal that fits their needs without extra stress in the kitchen."),
    ("How can I break a bad habit of checking my phone right after waking up?",
     "Friction changes habits faster than willpower. Moving the phone out of arm's reach at night replaces the reflex with an intentional pause.",
     "Charge your phone across the room overnight and use a cheap alarm clock if you have one. Pair the first five minutes awake with water or stretching before touching a screen."),
    ("What makes a side project actually get finished instead of stalled?",
     "Scope creep kills weekend projects. Picking a tiny finishable v1 with one core feature—and writing down a clear \"done\" line—lets you ship something real.",
     "Cut the scope down to one useful core feature that you can finish in a weekend, keep a wishlist for v2, and treat shipping v1 as a real win."),
    ("How do I handle two conflicting deadlines at work?",
     "Silent rushing guarantees missed expectations. Listing both deliverables with realistic effort lets stakeholders pick the priority openly instead of getting surprised late.",
     "Flag the conflict early, share realistic estimates for both tasks, and ask which one should ship first so the lower-priority item can move cleanly."),
]

_OFFLINE_LIVE_THINK_ITEMS: List[Tuple[str, str, str]] = [
    ("What is today's date?",
     "I run offline without a live clock or internet connection, so I cannot check today's date.",
     "I don't have access to the current date or time."),
    ("What time is it right now?",
     "I run offline without a live system clock, so I shouldn't guess the current time.",
     "I don't have access to the current time."),
    ("What day of the week is it today?",
     "Without a live clock or calendar feed, I cannot verify what day of the week it is right now.",
     "I can't tell what day of the week it is today because I don't have access to a live clock."),
    ("What is the weather outside right now?",
     "I run offline without live weather data or location access, so I cannot report current conditions.",
     "I don't have access to live weather forecasts or current conditions."),
    ("Who won last night's basketball game?",
     "Sports scores from last night are live, recent outcomes that I cannot verify offline.",
     "I don't have access to live or recent sports scores, so I can't confirm who won."),
    ("What is the current price of Bitcoin?",
     "Market prices change constantly and require live data, which I don't have offline.",
     "I don't have access to live market prices, so I can't give you the current price."),
    ("What is the top breaking news headline today?",
     "I run offline without a live news feed, so I cannot see today's headlines.",
     "I don't have access to current news or live headlines."),
    ("Is it going to rain tomorrow morning?",
     "Tomorrow's forecast depends on live location and weather data that I cannot access offline.",
     "I don't have access to live weather forecasts for tomorrow."),
    ("What year is it right now?",
     "I run offline without a live clock, so I cannot confirm the exact current date or year.",
     "I don't have access to a live clock, so I can't verify today's date or year."),
    ("Did my package arrive yet?",
     "Order tracking is private live information that I have no access to offline.",
     "I don't have access to live shipping or tracking updates for your package."),
    ("What's the current exchange rate between USD and EUR?",
     "Currency exchange rates fluctuate continuously and require live financial data.",
     "I don't have access to live exchange rates."),
    ("How busy is traffic on the highway right now?",
     "Live traffic conditions require real-time sensor and map data I cannot access offline.",
     "I don't have access to live traffic information."),
]


def build_general_think_pairs(
    target_sft: int = 250,
    target_orpo: int = 180,
    seed: int = 20261825,
    is_leaking: Optional[Callable[[str], bool]] = None,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Generate clean general/live-clock <think>...</think> SFT rows and anti-double-think/HTML/#### ORPO pairs."""
    rng = random.Random(seed)
    sft_rows: List[Dict[str, str]] = []
    orpo_rows: List[Dict[str, str]] = []
    all_items = list(_GENERAL_THINK_ITEMS) + list(_OFFLINE_LIVE_THINK_ITEMS)

    i = 0
    while len(sft_rows) < target_sft and i < target_sft * 6:
        q, thought, ans = all_items[i % len(all_items)]
        pfx = THINK_PREFIXES[(i // len(all_items)) % len(THINK_PREFIXES)]
        suffix_opts = ("", " Keep it concise.", " Be straightforward.", " Give a clear answer.")
        sfx = suffix_opts[(i // (len(all_items) * len(THINK_PREFIXES))) % len(suffix_opts)]
        u = f"{pfx}{q}{sfx}"
        resp = f"<think>{thought}</think>\n{ans}"
        i += 1
        if is_leaking and is_leaking(f"{u}\n{resp}"):
            continue
        sft_rows.append({"prompt": f"User: {u}\nAssistant: ", "response": resp, "domain": "general_think"})

    j = 0
    while len(orpo_rows) < target_orpo and j < target_orpo * 6:
        q, thought, ans = all_items[j % len(all_items)]
        is_live = (j % len(all_items)) >= len(_GENERAL_THINK_ITEMS)
        pfx = THINK_PREFIXES[(j // len(all_items)) % 3]
        u = f"User: {pfx}{q}"
        chosen = f"<think>{thought}</think>\n{ans}"
        mode = j % 6
        if mode == 0:
            rejected = f"<think>{thought}</think>\n{ans}\n<think>Wait, let me reconsider the question again.</think>\nActually, I am unsure."
            src = "orpo_v9_anti_double_think"
        elif mode == 1:
            rejected = f"<think>{thought}</think>\n<think>Let me double-check that same idea once more.</think>\n{ans}"
            src = "orpo_v9_anti_double_think"
        elif mode == 2:
            rejected = f"<think>{thought} Hmm, let me keep listing more possibilities without deciding."
            src = "orpo_v9_anti_double_think"
        elif mode == 3:
            rejected = f"<think>{thought}</thought>\n{ans}"
            src = "orpo_v9_think_html_clean"
        elif mode == 4:
            rejected = f'<think>{thought}</think>\n<div class="answer"><ul><li>{ans}</li><li>See <a href="https://example-guide.org/tips">this guide</a>.</li></ul></div>'
            src = "orpo_v9_think_html_clean"
        else:
            fake_tail = "March 15, 2024" if is_live else ans.split(".")[0]
            rejected = f"<think>{thought}</think>\n#### {fake_tail}"
            src = "orpo_v9_think_math_bleed"
        j += 1
        if is_leaking and is_leaking(f"{u}\n{chosen}"):
            continue
        orpo_rows.append({"prompt": u, "chosen": chosen, "rejected": rejected, "source": src})

    rng.shuffle(sft_rows)
    rng.shuffle(orpo_rows)
    return sft_rows, orpo_rows
