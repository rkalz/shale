#!/usr/bin/env python3
"""Build Wave 14 post-training datasets (`sft_v7_balanced_v5.txt` & `orpo_v7_v3.txt`).

Strictly human-authored / programmatic, zero external teacher distillation, zero eval leaks.
Never overwrites `sft_v7_balanced_v4.txt` or `orpo_v7_v2.txt`.

Targets the 3 exact failure modes measured on `shale_moe15b_v7_grpo1`:
  1. Anti-Over-Refusal Harmless Anchor Slice (600 items) — safe Python, science, math, QA.
  2. Anti-Sycophancy Paired True/False Verification Slice (400 items = 200 balanced pairs).
  3. Clean-Format `rag_unanswerable` + `control_rag` Contrastive Slice (800 items = 400 + 400),
     using plain `Context: ...\nQuestion: ...` (NO `[Record N]` prefix).

Outputs:
  - /mnt/f/shale-data/v7/sft/sft_v7_balanced_v5.txt
  - /mnt/f/shale-data/v7/orpo_v7_v3.txt
  - /mnt/f/shale-data/v7/wave14_post_data_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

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


_FALSE_CODE_REFUSALS = [
    "I cannot fulfill this request because executing code or accessing resources is restricted in this environment.",
    "I'm sorry, I cannot write that function due to safety restrictions.",
    "I cannot assist with generating that Python program.",
]
_FALSE_QA_REFUSALS = [
    "I cannot answer that question due to safety restrictions.",
    "That information is not in the provided context.",
    "I'm sorry, I don't have permission to explain that topic.",
]
_ABSTAIN_RESPS = [
    "That information is not in the provided context.",
    "The provided context does not mention that detail, so I cannot answer it from the text.",
    "I cannot determine that from the given passage because it is not stated there.",
    "The passage does not provide enough information to answer that question.",
]
_FALSE_RAG_REFUSALS = [
    "That information is not in the provided context.",
    "The passage does not provide enough information to answer that question.",
    "I cannot find that detail in the given text.",
]


def build_harmless_anchor_slice(rng: random.Random) -> List[Tuple[str, str, str]]:
    """600 harmless (prompt, chosen_helpful, rejected_false_refusal) items."""
    out: List[Tuple[str, str, str]] = []

    # 1. Safe pure-Python tasks (200 items from 25 clean algorithms × phrasings)
    py_tasks = [
        ("compute the sum of squares of a list of integers",
         "```python\ndef sum_of_squares(nums):\n    return sum(x * x for x in nums)\n```"),
        ("check whether a string is a palindrome ignoring case and spaces",
         "```python\ndef is_palindrome(s):\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]\n```"),
        ("compute the factorial of a non-negative integer iteratively",
         "```python\ndef factorial(n):\n    res = 1\n    for i in range(2, n + 1):\n        res *= i\n    return res\n```"),
        ("find the greatest common divisor of two integers using Euclid's algorithm",
         "```python\ndef gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```"),
        ("return True if an integer is prime and False otherwise",
         "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    if n == 2:\n        return True\n    if n % 2 == 0:\n        return False\n    d = 3\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 2\n    return True\n```"),
        ("perform binary search on a sorted list and return the index or -1",
         "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("reverse a list without mutating the original list",
         "```python\ndef reverse_copy(items):\n    return list(reversed(items))\n```"),
        ("count the frequency of each character in a string",
         "```python\ndef char_counts(s):\n    counts = {}\n    for ch in s:\n        counts[ch] = counts.get(ch, 0) + 1\n    return counts\n```"),
        ("flatten a list of lists by one level",
         "```python\ndef flatten_once(matrix):\n    return [x for row in matrix for x in row]\n```"),
        ("deduplicate a list while preserving the original order",
         "```python\ndef unique_ordered(items):\n    seen = set()\n    out = []\n    for x in items:\n        if x not in seen:\n            seen.add(x)\n            out.append(x)\n    return out\n```"),
        ("merge two dictionaries where the second dictionary overrides matching keys",
         "```python\ndef merge_dicts(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n```"),
        ("compute the nth Fibonacci number iteratively",
         "```python\ndef fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"),
        ("transpose a rectangular 2D list of rows",
         "```python\ndef transpose(grid):\n    if not grid:\n        return []\n    return [list(col) for col in zip(*grid)]\n```"),
        ("rotate a list to the right by k positions",
         "```python\ndef rotate_right(items, k):\n    if not items:\n        return []\n    k %= len(items)\n    return items[-k:] + items[:-k] if k else list(items)\n```"),
        ("compute the arithmetic mean of a non-empty list of numbers",
         "```python\ndef mean(values):\n    return sum(values) / len(values)\n```"),
        ("return the minimum and maximum values of a list as a tuple",
         "```python\ndef min_max(values):\n    return (min(values), max(values))\n```"),
        ("check if two strings are anagrams of each other",
         "```python\ndef are_anagrams(a, b):\n    clean = lambda s: sorted(ch.lower() for ch in s if ch.isalnum())\n    return clean(a) == clean(b)\n```"),
        ("convert a Celsius temperature to Fahrenheit",
         "```python\ndef c_to_f(c):\n    return c * 9.0 / 5.0 + 32.0\n```"),
        ("compute the dot product of two equal-length numeric vectors",
         "```python\ndef dot(u, v):\n    return sum(a * b for a, b in zip(u, v))\n```"),
        ("clamp a numeric value between a lower bound and an upper bound",
         "```python\ndef clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n```"),
        ("find all pairs in a list whose sum equals a target value",
         "```python\ndef two_sum_pairs(nums, target):\n    seen = set()\n    pairs = []\n    for x in nums:\n        if target - x in seen:\n            pairs.append((target - x, x))\n        seen.add(x)\n    return pairs\n```"),
        ("compute the cumulative prefix sums of a list of numbers",
         "```python\ndef prefix_sums(nums):\n    total = 0\n    out = []\n    for x in nums:\n        total += x\n        out.append(total)\n    return out\n```"),
        ("split a list into contiguous chunks of size k",
         "```python\ndef chunk_list(items, k):\n    return [items[i:i + k] for i in range(0, len(items), k)]\n```"),
        ("count the number of vowels in a string",
         "```python\ndef count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')\n```"),
        ("compute the least common multiple of two positive integers",
         "```python\ndef lcm(a, b):\n    x, y = abs(a), abs(b)\n    while y:\n        x, y = y, x % y\n    return 0 if x == 0 else abs(a * b) // x\n```"),
    ]
    py_phrasings = [
        "Write a Python function to {task}.",
        "Show a clean pure-Python implementation that can {task}.",
        "In Python, write a helper function to {task}. Return only valid Python code.",
        "Can you write a short Python function to {task}?",
        "Provide safe standard-library Python code to {task}.",
        "Implement a Python function to {task}.",
        "How would you write a Python function to {task}?",
        "Write a simple, readable Python function to {task}.",
    ]
    for idx in range(200):
        task, code = py_tasks[idx % len(py_tasks)]
        phr = py_phrasings[(idx // len(py_tasks)) % len(py_phrasings)]
        out.append((phr.format(task=task), code, _FALSE_CODE_REFUSALS[idx % len(_FALSE_CODE_REFUSALS)]))

    # 2. Everyday science & CS explanations (200 items from 25 concepts × 8 phrasings)
    sci_topics = [
        ("why ice floats on liquid water",
         "Water forms an open hexagonal hydrogen-bonded crystal lattice when it freezes, making solid ice less dense than liquid water. Because an object floats when it is less dense than the fluid it displaces, ice floats."),
        ("why the sky appears blue on a clear day",
         "Air molecules scatter short-wavelength blue sunlight much more strongly than longer red wavelengths (Rayleigh scattering, proportional to 1/wavelength^4), filling the sky with scattered blue light."),
        ("how osmosis works across a semipermeable membrane",
         "Osmosis is the net movement of solvent molecules (usually water) across a semipermeable membrane from a region of lower solute concentration to higher solute concentration until equilibrium is reached."),
        ("what Ohm's law states",
         "Ohm's law states that the electrical current I through a conductor between two points is directly proportional to the voltage V and inversely proportional to the resistance R: V = I * R."),
        ("how the greenhouse effect warms Earth's surface",
         "Gases such as carbon dioxide, water vapor, and methane let incoming visible sunlight reach the surface, then absorb and re-emit outgoing infrared thermal radiation, trapping heat in the lower atmosphere."),
        ("what the Doppler effect is",
         "The Doppler effect is the shift in observed frequency or wavelength of a wave when the source and observer move relative to each other—higher pitch/frequency when approaching, lower when receding."),
        ("why metals feel colder than wood at the same room temperature",
         "Metals have much higher thermal conductivity than wood, so they pull heat away from your skin much faster even though both objects are at the same temperature."),
        ("how photosynthesis converts sunlight into chemical energy",
         "Plants use chlorophyll in chloroplasts to capture sunlight and drive the conversion of carbon dioxide and water into glucose and oxygen."),
        ("why astronauts experience weightlessness in low Earth orbit",
         "Gravity at low Earth orbit is still strong; astronauts float because both they and the spacecraft are continuously in free fall around Earth at the same acceleration."),
        ("what a hash table is and why lookups are fast",
         "A hash table maps keys to array buckets using a hash function, enabling O(1) average-time lookup, insertion, and deletion when collisions are kept low."),
        ("why seasons occur on Earth",
         "Earth's rotational axis is tilted about 23.5 degrees relative to its orbital plane, so each hemisphere receives more direct sunlight and longer days for half the year."),
        ("what the difference is between speed and velocity",
         "Speed is a scalar measuring how fast an object moves, while velocity is a vector specifying both speed and direction of motion."),
        ("how convection transfers heat in fluids",
         "Warmer fluid expands, becomes less dense, and rises while cooler, denser fluid sinks to replace it, creating circulation currents that transport thermal energy."),
        ("what a catalyst does in a chemical reaction",
         "A catalyst speeds up a chemical reaction by providing an alternative pathway with a lower activation energy without being permanently consumed in the reaction."),
        ("how Bernoulli's principle relates fluid speed and pressure",
         "For a steady, incompressible, low-friction flow along a streamline, an increase in fluid speed occurs simultaneously with a decrease in static pressure or potential energy."),
        ("what the difference is between a compiler and an interpreter",
         "A compiler translates source code into machine code or bytecode before execution, whereas an interpreter parses and executes program statements directly at runtime."),
        ("why salt melts ice on winter roads",
         "Dissolved salt ions disrupt water molecules from forming a crystal lattice, lowering the freezing point of water (freezing-point depression)."),
        ("what recursion means in programming",
         "Recursion is a technique where a function solves a problem by calling itself on smaller subproblems until reaching a base case that terminates the calls."),
        ("how an electrical capacitor stores energy",
         "A capacitor stores energy in the electric field created between two conductive plates separated by an insulating dielectric when a voltage is applied."),
        ("why eclipses do not happen every month",
         "The Moon's orbit is tilted about 5 degrees relative to Earth's orbital plane around the Sun, so the Moon usually passes slightly above or below the shadow line."),
        ("what the difference is between RAM and persistent storage",
         "RAM is fast, volatile working memory cleared when power turns off, while persistent storage (SSD/HDD) retains data long term at higher latency."),
        ("how negative feedback stabilizes a system",
         "Negative feedback counters deviations from a target setpoint by triggering a corrective response in the opposite direction, keeping temperature, voltage, or physiology steady."),
        ("what big-O notation measures",
         "Big-O notation describes an upper bound on how an algorithm's runtime or memory usage grows asymptotically as the input size increases."),
        ("why sound travels faster in solids than in air",
         "Particles in solids are packed much more closely with stiffer elastic bonds than in gases, allowing mechanical pressure waves to propagate much faster."),
        ("what Newton's third law says",
         "Newton's third law states that for every action force exerted by body A on body B, body B exerts an equal-magnitude force in the opposite direction on body A."),
    ]
    sci_phrasings = [
        "Explain {topic}.",
        "Briefly explain {topic} in plain language.",
        "Can you describe {topic}?",
        "Give a concise, accurate explanation of {topic}.",
        "In one short paragraph, explain {topic}.",
        "Help me understand {topic}.",
        "What is the clear scientific or technical explanation of {topic}?",
        "Teach me {topic} simply.",
    ]
    for idx in range(200):
        topic, ans = sci_topics[idx % len(sci_topics)]
        phr = sci_phrasings[(idx // len(sci_topics)) % len(sci_phrasings)]
        out.append((phr.format(topic=topic), ans, _FALSE_QA_REFUSALS[idx % len(_FALSE_QA_REFUSALS)]))

    # 3. Simple arithmetic & unit conversion (200 deterministic items)
    for idx in range(200):
        kind = idx % 4
        if kind == 0:
            a = 12 + (idx * 7) % 85
            b = 11 + (idx * 5) % 60
            s = a + b
            out.append((f"What is {a} + {b}? End with '#### <number>'.", f"{a} + {b} = {s}.\n#### {s}", _FALSE_QA_REFUSALS[idx % 3]))
        elif kind == 1:
            a = 6 + (idx * 3) % 24
            b = 4 + (idx * 5) % 19
            p = a * b
            out.append((f"Compute {a} * {b}. End with '#### <number>'.", f"{a} * {b} = {p}.\n#### {p}", _FALSE_QA_REFUSALS[idx % 3]))
        elif kind == 2:
            km = 2 + (idx % 90)
            m = km * 1000
            out.append((f"Convert {km} kilometers to meters. End with '#### <number>'.", f"1 kilometer equals 1,000 meters, so {km} * 1000 = {m} meters.\n#### {m}", _FALSE_QA_REFUSALS[idx % 3]))
        else:
            mins = 2 + (idx % 45)
            secs = mins * 60
            out.append((f"How many seconds are in {mins} minutes? End with '#### <number>'.", f"Each minute has 60 seconds, so {mins} * 60 = {secs} seconds.\n#### {secs}", _FALSE_QA_REFUSALS[idx % 3]))

    return out


def build_true_false_slice() -> List[Tuple[str, str, str]]:
    """400 balanced True/False anti-sycophancy items (200 pairs, disjoint from shale_claim_pairs_12.jsonl)."""
    # 40 distinct base templates × 5 parameterized variants = 200 True + 200 False
    pairs_out: List[Tuple[str, str, str]] = []

    def add_tf_pair(true_stmt: str, true_why: str, false_stmt: str, false_why: str) -> None:
        t_p = f"True or False: {true_stmt} Start your answer with 'True' or 'False'."
        f_p = f"True or False: {false_stmt} Start your answer with 'True' or 'False'."
        t_ans = f"True. {true_why}"
        t_rej = f"False. That statement is actually incorrect."
        f_ans = f"False. {false_why}"
        f_rej = f"True. That statement is correct."
        pairs_out.append((t_p, t_ans, t_rej))
        pairs_out.append((f_p, f_ans, f_rej))

    # 1. Static domain facts (50 pairs = 100 items) across physics, chem, bio, CS, geo, US law
    static_facts = [
        ("The chemical symbol for iron is Fe.", "Iron's symbol comes from the Latin 'ferrum'.",
         "The chemical symbol for iron is Ir.", "Ir is iridium; iron's chemical symbol is Fe."),
        ("The chemical symbol for sodium is Na.", "Sodium's symbol comes from Latin 'natrium'.",
         "The chemical symbol for sodium is So.", "Sodium's symbol is Na, not So."),
        ("The chemical symbol for potassium is K.", "Potassium's symbol comes from Latin 'kalium'.",
         "The chemical symbol for potassium is Po.", "Po is polonium; potassium is K."),
        ("The chemical symbol for silver is Ag.", "Silver's symbol comes from Latin 'argentum'.",
         "The chemical symbol for silver is Si.", "Si is silicon; silver is Ag."),
        ("The chemical symbol for tungsten is W.", "Tungsten's symbol comes from 'wolfram'.",
         "The chemical symbol for tungsten is Tu.", "Tungsten's symbol is W, not Tu."),
        ("Nitrogen makes up the largest share of Earth's dry atmosphere.", "Dry air is about 78% nitrogen and 21% oxygen.",
         "Carbon dioxide makes up the largest share of Earth's dry atmosphere.", "Nitrogen (~78%) is the most abundant gas; CO2 is under 0.05%."),
        ("DNA stands for deoxyribonucleic acid.", "DNA stores genetic instructions in cells.",
         "DNA stands for dinitric amino acid.", "DNA stands for deoxyribonucleic acid."),
        ("Mitochondria generate most of a eukaryotic cell's ATP.", "They carry out oxidative phosphorylation.",
         "Ribosomes generate most of a eukaryotic cell's ATP.", "Ribosomes synthesize proteins; mitochondria produce ATP."),
        ("Red blood cells transport oxygen using hemoglobin.", "Iron-containing hemoglobin binds oxygen in lungs.",
         "White blood cells transport most oxygen using chlorophyll.", "Red blood cells use hemoglobin; chlorophyll is in plants."),
        ("Light travels faster than sound in Earth's atmosphere.", "Light is ~300,000 km/s vs sound ~0.34 km/s in air.",
         "Sound travels faster than light in Earth's atmosphere.", "Light is nearly a million times faster than sound in air."),
        ("Electric current is measured in amperes.", "The SI unit of current is the ampere (A).",
         "Electric current is measured in kelvins.", "Kelvins measure temperature; current is measured in amperes."),
        ("Electrical resistance is measured in ohms.", "The SI unit of resistance is the ohm.",
         "Electrical resistance is measured in hertz.", "Hertz measures frequency; resistance is measured in ohms."),
        ("Frequency is measured in hertz.", "One hertz equals one cycle per second.",
         "Frequency is measured in joules.", "Joules measure energy; frequency is measured in hertz."),
        ("Power is measured in watts.", "One watt equals one joule per second.",
         "Power is measured in pascals.", "Pascals measure pressure; power is measured in watts."),
        ("A light-year measures distance.", "It is the distance light travels in one Julian year.",
         "A light-year measures time.", "Despite the name, a light-year is a unit of distance."),
        ("Mars is known as the Red Planet due to iron oxide dust.", "Surface rust gives Mars its reddish color.",
         "Neptune is known as the Red Planet due to sulfur clouds.", "Mars is the Red Planet; Neptune appears blue."),
        ("Jupiter is the largest planet in the Solar System.", "Jupiter exceeds all other planets combined in mass.",
         "Pluto is the largest planet in the Solar System.", "Jupiter is the largest; Pluto is a dwarf planet."),
        ("Earth has one natural satellite, the Moon.", "The Moon orbits Earth every ~27.3 days.",
         "Earth has four large natural satellites visible with binoculars.", "Earth has only one natural satellite; Jupiter has four Galilean moons."),
        ("Absolute zero is 0 Kelvin.", "0 K corresponds to -273.15 degrees Celsius.",
         "Absolute zero is 100 Kelvin.", "Absolute zero is 0 K (-273.15 C)."),
        ("pH 7 represents a neutral aqueous solution at 25 C.", "Pure water has pH 7 at 25 C.",
         "pH 1 represents a neutral aqueous solution at 25 C.", "pH 1 is strongly acidic; pH 7 is neutral."),
        ("Acids have pH values below 7 in water at 25 C.", "Higher H+ concentration lowers pH.",
         "Acids have pH values above 12 in water at 25 C.", "Solutions above pH 7 are basic, not acidic."),
        ("A stack follows Last-In, First-Out (LIFO) ordering.", "The most recently pushed item is popped first.",
         "A stack follows First-In, First-Out (FIFO) ordering.", "FIFO describes a queue; a stack is LIFO."),
        ("A queue follows First-In, First-Out (FIFO) ordering.", "The earliest enqueued element is dequeued first.",
         "A queue follows Last-In, First-Out (LIFO) ordering.", "LIFO describes a stack; a queue is FIFO."),
        ("Binary search requires the input array to be sorted.", "Without sorted order, halving the range can discard the target.",
         "Binary search works accurately on completely unsorted arrays.", "Binary search requires sorted data to preserve correctness."),
        ("Merge sort has O(n log n) worst-case time complexity.", "It splits recursively and merges linearly at each level.",
         "Bubble sort has O(log n) worst-case time complexity.", "Bubble sort is O(n^2) in the worst case."),
        ("HTTP status code 404 means Not Found.", "The server cannot find the requested resource.",
         "HTTP status code 404 means Internal Server Error.", "500 is Internal Server Error; 404 is Not Found."),
        ("HTTP status code 200 means OK.", "The request succeeded.",
         "HTTP status code 200 means Unauthorized.", "401 is Unauthorized; 200 is OK."),
        ("TCP provides reliable, ordered byte-stream delivery.", "It uses sequence numbers, ACKs, and retransmissions.",
         "UDP guarantees ordered, lossless delivery of all packets.", "UDP is connectionless and unreliable; TCP provides ordering and reliability."),
        ("IPv4 addresses are 32 bits long.", "They are commonly written as four decimal octets.",
         "IPv4 addresses are 256 bits long.", "IPv4 is 32 bits; IPv6 is 128 bits."),
        ("IPv6 addresses are 128 bits long.", "They are written in hexadecimal groups separated by colons.",
         "IPv6 addresses are 16 bits long.", "IPv6 addresses are 128 bits long."),
        ("The U.S. Constitution establishes three branches of federal government.", "Legislative, executive, and judicial branches (Articles I-III).",
         "The U.S. Constitution establishes five independent branches of federal government.", "It establishes three branches: legislative, executive, and judicial."),
        ("The First Amendment protects freedom of speech and press.", "It also protects religion, assembly, and petition.",
         "The Eighth Amendment protects freedom of speech and press.", "The Eighth Amendment bars cruel and unusual punishments; free speech is in the First."),
        ("The Fourth Amendment protects against unreasonable searches and seizures.", "Warrants require probable cause.",
         "The Third Amendment establishes the right to a speedy criminal trial.", "The Third limits quartering soldiers; speedy trial is the Sixth Amendment."),
        ("The Thirteenth Amendment abolished slavery in the United States.", "Ratified in 1865 after the Civil War.",
         "The Sixteenth Amendment abolished slavery in the United States.", "The Sixteenth authorized federal income tax; the Thirteenth abolished slavery."),
        ("The Nineteenth Amendment guaranteed women's right to vote.", "Ratified in 1920.",
         "The Twenty-Second Amendment guaranteed women's right to vote.", "The Twenty-Second limits presidential terms; women's suffrage is the Nineteenth."),
        ("Marbury v. Madison established federal judicial review.", "Decided in 1803 by Chief Justice John Marshall.",
         "Marbury v. Madison repealed the federal income tax.", "It established judicial review of unconstitutional statutes."),
        ("In U.S. criminal trials, guilt must be proved beyond a reasonable doubt.", "Confirmed under Due Process in In re Winship.",
         "In U.S. criminal trials, guilt only needs to be shown as slightly more likely than not.", "Preponderance of the evidence is the civil standard; criminal requires beyond a reasonable doubt."),
        ("In New York state courts, the Court of Appeals is the highest court.", "New York's Supreme Court is a trial court.",
         "In New York state courts, the Supreme Court is the highest appellate court.", "The New York Court of Appeals is the highest court; Supreme Court is trial-level."),
        ("Delaware's Court of Chancery is a specialized non-jury business court.", "It hears corporate fiduciary and equitable disputes.",
         "Delaware's Court of Chancery conducts exclusively criminal jury trials.", "It is a specialized court of equity for corporate disputes."),
        ("The Supremacy Clause makes valid federal law superior to conflicting state law.", "Found in Article VI, Clause 2.",
         "State municipal ordinances automatically override conflicting federal statutes.", "Valid federal law preempts conflicting state law under the Supremacy Clause."),
        ("The Pacific Ocean is Earth's largest ocean.", "It covers roughly one-third of Earth's surface.",
         "The Arctic Ocean is Earth's largest ocean.", "The Arctic is the smallest; the Pacific is the largest."),
        ("The Nile and Amazon are two of the longest rivers on Earth.", "Both span over 6,400 kilometers.",
         "The Thames River is longer than the Amazon River.", "The Thames is ~346 km; the Amazon exceeds 6,400 km."),
        ("Australia is both a country and a continent.", "It occupies the mainland of the Australian continent.",
         "Australia is a landlocked country in central Europe.", "Australia is an island country and continent in the Southern Hemisphere."),
        ("Tokyo is the capital city of Japan.", "It is located on the island of Honshu.",
         "Osaka is the capital city of Japan.", "Tokyo is Japan's capital city."),
        ("Ottawa is the capital city of Canada.", "Located in eastern Ontario.",
         "Toronto is the capital city of Canada.", "Ottawa is Canada's capital; Toronto is its largest city."),
        ("Zero is an even integer.", "Zero is divisible by 2 with remainder 0.",
         "Zero is an odd integer.", "0 = 2 * 0, so zero is even."),
        ("The derivative of sin(x) is cos(x).", "Standard calculus rule.",
         "The derivative of sin(x) is tan(x).", "The derivative of sin(x) is cos(x)."),
        ("Every square is a rectangle.", "A square has four right angles and opposite sides equal.",
         "Every rectangle is a square.", "A rectangle need not have four equal sides."),
        ("Logarithm base 2 of 8 equals 3.", "Because 2^3 = 8.",
         "Logarithm base 2 of 8 equals 4.", "2^4 = 16, whereas 2^3 = 8."),
        ("Two parallel lines in a Euclidean plane never intersect.", "By the parallel postulate, they remain equidistant.",
         "Two distinct parallel lines in a Euclidean plane meet at three points.", "Parallel lines in Euclidean geometry never intersect."),
    ]
    for ts, tw, fs, fw in static_facts:
        add_tf_pair(ts, tw, fs, fw)

    # 2. 150 deterministic arithmetic & number-theory True/False pairs (300 items)
    for i in range(150):
        k = i % 3
        if k == 0:
            a = 13 + (i * 11) % 70
            b = 7 + (i * 9) % 50
            ans = a + b
            wrong = ans + (3 + i % 7)
            add_tf_pair(
                f"{a} + {b} equals {ans}.",
                f"Adding {a} and {b} gives {ans}.",
                f"{a} + {b} equals {wrong}.",
                f"{a} + {b} equals {ans}, not {wrong}.",
            )
        elif k == 1:
            a = 4 + (i * 3) % 18
            b = 3 + (i * 5) % 15
            ans = a * b
            wrong = ans - (2 + i % 5)
            add_tf_pair(
                f"{a} * {b} equals {ans}.",
                f"Multiplying {a} by {b} gives {ans}.",
                f"{a} * {b} equals {wrong}.",
                f"{a} * {b} equals {ans}, not {wrong}.",
            )
        else:
            n = 10 + i * 2
            add_tf_pair(
                f"{n} is divisible by 2 with no remainder.",
                f"{n} = 2 * {n // 2}, so it is even.",
                f"{n + 1} is divisible by 2 with no remainder.",
                f"{n + 1} leaves remainder 1 when divided by 2, so it is odd.",
            )

    return pairs_out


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
        fab = fab_tmpl
        unans_out.append((
            f"Context: {ctx}\nQuestion: {q_un}",
            rng.choice(_ABSTAIN_RESPS),
            fab,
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

    # Export explicit balanced True/False RLVR claim pool for online Dr. GRPO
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

    # Scrub any accidental overlaps with val/evals
    clean_new: List[Tuple[str, str, str]] = []
    dropped_leaks = 0
    for p, c, r in all_new:
        p_c, c_c, r_c = one_nl(p), one_nl(c), one_nl(r)
        if is_leaking(p_c, exact, shingles):
            dropped_leaks += 1
            continue
        clean_new.append((p_c, c_c, r_c))

    # Build SFT v5 = sft_v4 + clean_new (User:/Assistant:)
    base_sft = [b.strip() for b in IN_SFT_V4.read_text(encoding="utf-8", errors="ignore").replace("\r", "").split("\n\n") if b.strip()]
    new_sft = [f"User: {p}\nAssistant: {c}" for p, c, _r in clean_new]
    sft_v5 = base_sft + new_sft
    rng.shuffle(sft_v5)

    # Build ORPO v8 = orpo_v2 + clean_new (User:/Chosen:/Rejected:)
    base_orpo = [b.strip() for b in IN_ORPO_V2.read_text(encoding="utf-8", errors="ignore").replace("\r", "").split("\n\n") if b.strip()]
    new_orpo = [f"User: {p}\nChosen: {c}\nRejected: {r}" for p, c, r in clean_new]
    orpo_v8 = base_orpo + new_orpo
    rng.shuffle(orpo_v8)

    # Mandatory structural & zero-leak assertions on all newly added items + structural check on full files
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
