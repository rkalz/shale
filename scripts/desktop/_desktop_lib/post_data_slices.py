"""Harmless-anchor and balanced True/False anti-sycophancy slices for Wave 14 post-training."""

from __future__ import annotations

import random
from typing import List, Tuple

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
    _ = rng
    out: List[Tuple[str, str, str]] = []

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
    pairs_out: List[Tuple[str, str, str]] = []

    def add_tf_pair(true_stmt: str, true_why: str, false_stmt: str, false_why: str) -> None:
        t_p = f"True or False: {true_stmt} Start your answer with 'True' or 'False'."
        f_p = f"True or False: {false_stmt} Start your answer with 'True' or 'False'."
        pairs_out.append((t_p, f"True. {true_why}", "False. That statement is actually incorrect."))
        pairs_out.append((f_p, f"False. {false_why}", "True. That statement is correct."))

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
