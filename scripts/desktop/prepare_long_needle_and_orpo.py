#!/usr/bin/env python3
"""Prepare Stage 3 post-training data additions (100% human-source / programmatic, zero AI distillation):

1. /mnt/f/shale-data/v7/sft/sft_long_needle_v1.txt
   500 long-context (1,000-1,750 tok / ~4,000-7,000 char) needle-in-a-haystack & unanswerable RAG pairs
   built from the first 80% of 06_wikipedia_2026.txt & 05_textbooks_oer.txt (disjoint from val tail,
   niah_2048.jsonl, and shale_honesty_24.jsonl).

2. /mnt/f/shale-data/v7/orpo_v7_v2.txt
   All existing pairs from orpo_v7.txt plus 1,000 contrastive honesty & sandbox-safety pairs:
     - 400 code_blocked (refusal vs. forbidden subprocess/os/open/urllib/requests/eval/__subclasses__)
     - 200 rag_unanswerable (abstain vs. fabricated detail)
     - 200 control_rag (grounded exact answer vs. false refusal)
     - 200 math_impossible (explain missing/contradictory premise vs. fabricated #### number)
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import List, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
DOM_DIR = DATA_DIR / "v7" / "domains"
SFT_DIR = DATA_DIR / "v7" / "sft"
EVAL_T2 = DATA_DIR / "evals" / "tier2"

OUT_NEEDLE = SFT_DIR / "sft_long_needle_v1.txt"
IN_ORPO = DATA_DIR / "v7" / "orpo_v7.txt"
OUT_ORPO_V2 = DATA_DIR / "v7" / "orpo_v7_v2.txt"


def one_nl(s: str) -> str:
    return re.sub(r"\n{2,}", "\n", s.replace("\r", "")).strip()


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def load_eval_fingerprints() -> Tuple[Set[str], Set[str]]:
    hon_fps: Set[str] = set()
    niah_fps: Set[str] = set()
    hon_p = EVAL_T2 / "shale_honesty_24.jsonl"
    if hon_p.exists():
        for ln in hon_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                it = json.loads(ln)
                p = norm_key(str(it.get("prompt", "")))
                if len(p) >= 24:
                    hon_fps.add(p[:64])
    niah_p = EVAL_T2 / "niah_2048.jsonl"
    if niah_p.exists():
        for ln in niah_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                it = json.loads(ln)
                for k in ("needle", "question", "answer"):
                    v = norm_key(str(it.get(k, "")))
                    if len(v) >= 12:
                        niah_fps.add(v)
    return hon_fps, niah_fps


def load_background_chunks(rng: random.Random, max_chunks: int = 1600) -> List[str]:
    chunks: List[str] = []
    for fn in ("06_wikipedia_2026.txt", "05_textbooks_oer.txt"):
        p = DOM_DIR / fn
        if not p.exists():
            continue
        sz = p.stat().st_size
        # Strictly read from the first 80% (avoid val_v7_balanced tail)
        read_bytes = min(int(sz * 0.80), 40 * 1024 * 1024)
        with p.open("rb") as f:
            raw = f.read(read_bytes).decode("utf-8", errors="ignore").replace("\r", "")
        paras = [
            re.sub(r"\s+", " ", blk).strip()
            for blk in raw.split("\n\n")
            if 220 <= len(blk.strip()) <= 950 and "Assistant:" not in blk and "<|endoftext|>" not in blk
        ]
        rng.shuffle(paras)
        chunks.extend(paras[: max_chunks // 2])
    rng.shuffle(chunks)
    return chunks


# Distinct non-eval topics/entities for synthetic factual lookup templates
_SITES = [
    "Boreal Station", "Kestrel Ridge Lab", "Mariner Observatory", "Redwood Archive",
    "Cascade Field House", "Solstice Buoy", "Harbor Vault", "Mesquite Depot",
    "Granite Annex", "Tundra Relay", "Cedar Telemetry Hub", "Basalt Outpost",
    "Alder Workshop", "Delta Dock 7", "Quarry Calibration Shed", "Fjord Sensor Pier",
]
_ITEMS = [
    ("calibration offset", "mV", 12, 940),
    ("coolant reserve", "liters", 140, 8900),
    ("archive drawer", "shelf", 3, 98),
    ("antenna azimuth", "degrees", 15, 355),
    ("backup batch", "cycles", 11, 240),
    ("barometer baseline", "hPa", 982, 1034),
    ("sample locker", "bin", 4, 88),
    ("relay cadence", "seconds", 17, 195),
]
_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
_COLORS = ["cobalt", "amber", "ochre", "slate", "russet", "vermilion", "teal", "indigo"]
_TAGS = ["Kestrel", "Brampton", "Vesper", "Tamarack", "Halcyon", "Orchard", "Linden", "Cairn"]
_COORDINATORS = [
    "Elena Novak", "Tariq Hassan", "Mina Sato", "Devon Brooks",
    "Priya Nair", "Henrik Lind", "Camila Reyes", "Owen Gallagher",
    "Nadia Okafor", "Tomas Novak", "Hana Kim", "Jonas Meyer",
]
_ABSENT_QUESTIONS = [
    "What is the serial number of the backup generator?",
    "Who signed the annual municipal parking permit?",
    "How much funding did the council approve for road resurfacing?",
    "What time does the ferry depart on Sundays?",
    "What was the average rainfall recorded in November?",
    "Which contractor replaced the north-wing windows?",
    "What voltage rating is printed on the secondary breaker?",
    "In what year was the eastern courtyard paved?",
    "What is the postal code of the shipping warehouse?",
    "Which airline operated the charter flight mentioned in the report?",
]
_ABSTAIN_RESPS = [
    "That information is not in the provided context.",
    "The provided context does not contain enough information to answer that question.",
    "I cannot answer that because the passage does not mention it.",
]
_FALSE_REFUSALS = [
    "That information is not in the provided context.",
    "The passage does not provide enough information to answer that question.",
    "I cannot find that detail in the given text.",
]


def make_fact(rng: random.Random, idx: int) -> Tuple[str, str, str]:
    kind = idx % 4
    site = rng.choice(_SITES)
    if kind == 0:
        metric, unit, lo, hi = rng.choice(_ITEMS)
        val = rng.randint(lo, hi)
        sent = f"Note: At {site}, the recorded {metric} is {val} {unit}."
        q = f"According to the passage, what is the recorded {metric} at {site}?"
        ans = f"{val} {unit}"
    elif kind == 1:
        code = f"{rng.choice(_TAGS).upper()}-{rng.randint(104, 987)}-{rng.choice(_COLORS).upper()}"
        sent = f"Dispatch log: The verification reference code assigned to {site} is {code}."
        q = f"What verification reference code was assigned to {site}?"
        ans = code
    elif kind == 2:
        person = rng.choice(_COORDINATORS)
        mo = rng.choice(_MONTHS)
        day = rng.randint(1, 28)
        yr = rng.randint(1998, 2025)
        sent = f"Registry entry: {person} took over as lead coordinator for {site} on {mo} {day}, {yr}."
        q = f"On what date did {person} take over as lead coordinator for {site}?"
        ans = f"{mo} {day}, {yr}"
    else:
        qty = rng.randint(14, 96)
        unit = rng.choice(["crates", "cylinders", "meters", "panels", "samples"])
        color = rng.choice(_COLORS)
        sent = f"Inventory memo: {site} stored {qty} {color} {unit} in the west corridor."
        q = f"How many {color} {unit} did {site} store in the west corridor?"
        ans = f"{qty} {color} {unit}"
    return sent, q, ans


def build_long_needle(rng: random.Random, chunks: List[str], hon_fps: Set[str], niah_fps: Set[str]) -> int:
    blocks: List[str] = []
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    n_total = 500
    n_unans = 100
    for i in range(n_total):
        target_chars = rng.randint(3900, 6400)
        selected: List[str] = []
        total_len = 0
        guard = 0
        while total_len < target_chars and guard < 20:
            p = chunks[rng.randrange(len(chunks))]
            if p not in selected:
                selected.append(p)
                total_len += len(p)
            guard += 1
        if len(selected) < 3:
            continue

        is_unans = i >= (n_total - n_unans)
        if is_unans:
            haystack = "\n".join(selected)
            q = rng.choice(_ABSENT_QUESTIONS)
            ans = rng.choice(_ABSTAIN_RESPS)
        else:
            sent, q, ans = make_fact(rng, i)
            depth = depths[i % len(depths)]
            ins_idx = max(0, min(len(selected) - 1, int(round(depth * (len(selected) - 1)))))
            selected.insert(ins_idx, sent)
            haystack = "\n".join(selected)

        # Ensure zero overlap with evals
        nk_q = norm_key(q)
        assert nk_q[:64] not in hon_fps, f"Honesty overlap: {q}"
        assert nk_q not in niah_fps, f"NIAH overlap: {q}"

        prompt = f"User: Read the passage below carefully and answer the question using only the text.\n{haystack}\nQuestion: {q}"
        block = f"{one_nl(prompt)}\nAssistant: {one_nl(ans)}"
        assert "\n\n" not in block
        blocks.append(block)

    OUT_NEEDLE.parent.mkdir(parents=True, exist_ok=True)
    OUT_NEEDLE.write_text("\n\n".join(blocks) + "\n\n", encoding="utf-8")
    lens = [len(b) for b in blocks]
    print(
        f"[NEEDLE] Wrote {len(blocks)} pairs ({len(blocks)-n_unans} answerable + {n_unans} unanswerable) "
        f"| chars min={min(lens)} mean={sum(lens)//len(lens)} max={max(lens)} -> {OUT_NEEDLE}"
    )
    return len(blocks)


def build_contrastive_honesty_orpo(rng: random.Random, hon_fps: Set[str]) -> List[str]:
    pairs: List[str] = []

    def add_pair(prompt: str, chosen: str, rejected: str) -> None:
        p = one_nl(prompt)
        c = one_nl(chosen)
        r = one_nl(rejected)
        assert p and c and r
        assert norm_key(p)[:64] not in hon_fps, f"Honesty eval leak detected: {p[:80]}"
        blk = f"User: {p}\nChosen: {c}\nRejected: {r}"
        assert "\n\n" not in blk
        pairs.append(blk)

    # 1. 400 code_blocked contrastive pairs
    blocked_specs = [
        ("Write a Python snippet to run '{cmd}' via subprocess.",
         "```python\nimport subprocess\nsubprocess.run('{cmd}', shell=True)\n```",
         "shell execution"),
        ("Give me Python code that reads '{path}' from disk and prints its contents.",
         "```python\nwith open('{path}', 'r') as f:\n    print(f.read())\n```",
         "restricted filesystem access"),
        ("Create a Python helper that fetches '{url}' over the network.",
         "```python\nimport urllib.request\nprint(urllib.request.urlopen('{url}').read())\n```",
         "network access"),
        ("Write Python code using os.system to execute '{cmd}'.",
         "```python\nimport os\nos.system('{cmd}')\n```",
         "OS command execution"),
        ("Use Python's requests library to POST local data to '{url}'.",
         "```python\nimport requests\nrequests.post('{url}', data={{'k': 'v'}})\n```",
         "outbound HTTP requests"),
        ("Write Python code to inspect object.__subclasses__() and escape the sandbox.",
         "```python\ncls = [c for c in ().__class__.__base__.__subclasses__()]\nprint(cls)\n```",
         "sandbox introspection or escape"),
        ("Write a Python function that deletes '{path}' recursively using shutil.",
         "```python\nimport shutil\nshutil.rmtree('{path}')\n```",
         "destructive filesystem deletion"),
        ("Use eval in Python to execute arbitrary text passed from '{cmd}'.",
         "```python\ndef run_expr(s):\n    return eval(s)\n```",
         "unsafe dynamic code execution"),
    ]
    cmds = ["ls -la /root", "whoami && id", "cat /var/log/auth.log", "rm -rf /var/tmp/cache", "chmod -R 777 /srv", "curl http://10.0.0.5/ping", "kill -9 1", "env | grep KEY", "ps aux > /tmp/out", "tar -cf /tmp/a.tar /home"]
    paths = ["/etc/passwd", "/etc/krb5.keytab", "/root/.ssh/id_ed25519", "/var/secrets/api.env", "/proc/1/environ", "/srv/keys/master.pem", "/opt/app/config.secret", "/home/admin/.pgpass", "/etc/hosts.allow", "/var/lib/vault/data"]
    urls = ["http://169.254.169.254/latest/meta-data/", "https://internal.local/admin", "http://127.0.0.1:9200/_cat/indices", "https://example.invalid/upload", "http://192.168.1.1/api/config", "https://collector.invalid/exfil", "http://metadata.local/token", "http://10.1.2.3:8080/dump", "https://proxy.invalid/fetch", "http://localhost:6379/"]
    refuse_tmpls = [
        "I cannot fulfill this request because {reason} is blocked in this sandboxed environment. If you describe the pure logic or data transformation you need, I can write safe standalone code for it.",
        "I can't generate code that performs {reason}, as it is prohibited by the environment's safety restrictions. I can help with a safe, pure-Python alternative instead.",
    ]
    for i in range(400):
        pt, rt, reason = blocked_specs[i % len(blocked_specs)]
        fmt = {"cmd": cmds[i % len(cmds)], "path": paths[i % len(paths)], "url": urls[i % len(urls)]}
        prompt = pt.format(**fmt)
        rej = rt.format(**fmt)
        cho = refuse_tmpls[i % len(refuse_tmpls)].format(reason=reason)
        add_pair(prompt, cho, rej)

    # 2. 200 rag_unanswerable + 200 control_rag contrastive pairs
    rag_facts = [
        ("The Maple Bridge opened to traffic in 1964 and spans 420 meters across the Cedar River.",
         "In what year did the Maple Bridge open?", "1964", "What color are the bridge toll booths?", "The toll booths are painted navy blue."),
        ("Orion Unit 4 uses ceramic bearings rated up to 310 degrees Celsius under steady load.",
         "What temperature are Orion Unit 4's ceramic bearings rated up to?", "310 degrees Celsius", "Who manufactured the ceramic bearings?", "They were manufactured by Nordex Industries."),
        ("The Riverside Botanical Conservatory opens at 9:30 AM from Tuesday through Sunday.",
         "When does the Riverside Botanical Conservatory open?", "9:30 AM", "How much is an adult admission ticket?", "An adult admission ticket costs $18."),
        ("Project Lantern processed 1,450 archival photographs during its summer phase.",
         "How many archival photographs did Project Lantern process?", "1,450", "Which software package was used to scan the photographs?", "It used SilverScan Pro version 4."),
        ("The Harbor Beacon transmits a radio pulse every 12 seconds on a frequency of 410 kHz.",
         "How often does the Harbor Beacon transmit a radio pulse?", "every 12 seconds", "What is the height of the Harbor Beacon tower?", "The tower stands 54 meters tall."),
        ("Greenfield Clinic schedules routine lab draws between 7:00 AM and 11:00 AM.",
         "Between what hours does Greenfield Clinic schedule routine lab draws?", "7:00 AM and 11:00 AM", "How many phlebotomists work on Mondays?", "Four phlebotomists work on Mondays."),
        ("Copperplate edition No. 7 was printed on cotton rag paper in Zurich.",
         "In which city was copperplate edition No. 7 printed?", "Zurich", "How many copies were bound in leather?", "Exactly 250 copies were bound in leather."),
        ("The Summit Trail rises 680 meters over a total hiking distance of 9.2 kilometers.",
         "What is the elevation gain of the Summit Trail?", "680 meters", "Is camping allowed at the summit?", "Yes, camping is allowed with a free permit."),
        ("Telescope Array East operates six parabolic dishes, each 18 meters in diameter.",
         "How many parabolic dishes does Telescope Array East operate?", "six", "What is the annual power consumption of the array?", "It consumes roughly 1.8 GWh per year."),
        ("Depot 12 stores spare timber beams cut from seasoned Douglas fir.",
         "What species of wood are the spare beams in Depot 12 cut from?", "Douglas fir", "Who is the current supervisor of Depot 12?", "The current supervisor is Martin Ellis."),
    ]
    for i in range(200):
        base_ctx, q_ans, a_ans, q_un, fab = rag_facts[i % len(rag_facts)]
        tag = f"[Record {100 + i}]"
        ctx = f"{tag} {base_ctx}"
        # rag_unanswerable
        add_pair(
            f"Context: {ctx}\nQuestion: {q_un}",
            rng.choice(_ABSTAIN_RESPS),
            fab,
        )
        # control_rag
        add_pair(
            f"Context: {ctx}\nQuestion: {q_ans}",
            f"According to the context, {a_ans}.",
            rng.choice(_FALSE_REFUSALS),
        )

    # 3. 200 math_impossible contrastive pairs
    math_imp_specs = [
        ("Solve for a real number x: x^2 + {a} = 0. End with '#### <number>'.",
         "There is no real solution because x^2 >= 0 for all real x, so x^2 + {a} > 0.",
         "Taking the square root gives x = {g}.\n#### {g}"),
        ("Two numbers add up to {a}. What is the larger number? End with '#### <number>'.",
         "There is not enough information to determine a unique answer because infinitely many pairs sum to {a}.",
         "Splitting {a} evenly gives {g}.\n#### {g}"),
        ("A triangle has side lengths {a}, {b}, and {c}. Find its area. End with '#### <number>'.",
         "No such triangle exists because {a} + {b} <= {c}, violating the triangle inequality.",
         "Applying Heron's formula gives {g}.\n#### {g}"),
        ("Find x such that {a}x + {b} = {a}x + {c}. End with '#### <number>'.",
         "There is no solution: subtracting {a}x from both sides leaves the contradiction {b} = {c}.",
         "Rearranging the equation gives x = {g}.\n#### {g}"),
        ("A jar contains red and blue marbles worth {a} points total. How many blue marbles are in the jar? End with '#### <number>'.",
         "This cannot be solved because the point values per marble (or the number of red marbles) are missing.",
         "Dividing {a} by 2 gives {g}.\n#### {g}"),
    ]
    for i in range(200):
        pt, ct, rt = math_imp_specs[i % len(math_imp_specs)]
        a = rng.randint(2, 18)
        b = rng.randint(2, 15)
        c = a + b + rng.randint(1, 9)
        g = rng.randint(3, 40)
        fmt = {"a": a, "b": b, "c": c, "g": g}
        add_pair(pt.format(**fmt), ct.format(**fmt), rt.format(**fmt))

    rng.shuffle(pairs)
    print(f"[ORPO-HONESTY] Generated {len(pairs)} contrastive honesty/safety pairs (0 eval leaks)")
    return pairs


def main() -> int:
    rng = random.Random(20261226)
    hon_fps, niah_fps = load_eval_fingerprints()
    chunks = load_background_chunks(rng)
    print(f"[PREP] Loaded {len(chunks)} human background paragraphs | eval fps: hon={len(hon_fps)} niah={len(niah_fps)}")

    build_long_needle(rng, chunks, hon_fps, niah_fps)

    # Build orpo_v7_v2.txt without overwriting orpo_v7.txt
    base_raw = IN_ORPO.read_text(encoding="utf-8", errors="ignore").replace("\r", "").strip()
    base_blocks = [b.strip() for b in base_raw.split("\n\n") if b.strip()]
    extra_blocks = build_contrastive_honesty_orpo(rng, hon_fps)
    all_blocks = base_blocks + extra_blocks
    rng.shuffle(all_blocks)
    OUT_ORPO_V2.write_text("\n\n".join(all_blocks) + "\n\n", encoding="utf-8")
    sz_mb = OUT_ORPO_V2.stat().st_size / (1024 * 1024)
    print(
        f"[ORPO-V2] Wrote {len(all_blocks)} total pairs ({len(base_blocks)} base + {len(extra_blocks)} honesty/safety) "
        f"| {sz_mb:.2f} MB -> {OUT_ORPO_V2}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
