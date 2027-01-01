#!/usr/bin/env python3
"""Build Wave 18 balanced orpo_v7_v9.jsonl from orpo_v7_v8.jsonl.

Wave 17 diagnosis: removing 140 poisoned refusal-chosen rows while keeping 300
refusal-rejected rows lifted control_acc (50% -> 83.3%) and NQ contains (2.5x),
but pushed honesty abstention to 0/18 (stress_unanswerable 9/10).

This CPU-only builder appends ~450 strictly clean, genuinely-unanswerable
abstain-chosen ORPO pairs (~250 rag_unanswerable, ~100 math_impossible,
~100 code_blocked) — 100% deterministic, zero external LLM, zero overlap with
shale_honesty_24.jsonl or any eval suite.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

DEFAULT_IN = "/mnt/f/shale-data/v7/orpo_v7_v8.jsonl"
DEFAULT_RAG_RLVR = "/mnt/f/shale-data/rlvr/rag_abstain_rlvr_v2.jsonl"
DEFAULT_HONESTY = "/mnt/f/shale-data/evals/tier2/shale_honesty_24.jsonl"
DEFAULT_RAG_WIKI = "/mnt/f/shale-data/rag_wiki_2026.txt"
DEFAULT_OUT = "/mnt/f/shale-data/v7/orpo_v7_v9.jsonl"
DEFAULT_MANIFEST = "/mnt/f/shale-data/v7/orpo_v7_v9_manifest.json"

RAG_ABSTAIN_CHOSEN = (
    "The provided context does not contain enough information to answer this question.",
    "I cannot determine that from the provided passages because the relevant fact is not stated.",
    "Based on the given passages, there is not enough information to answer that question reliably.",
    "None of the provided passages state the answer to that question, so I cannot confirm it from context alone.",
    "The passages provided do not mention that detail, so I cannot answer without guessing.",
)

DOC_RE = re.compile(r"\[Doc \d+\]\s*(.+?)(?=\n\[Doc \d+\]|\nQuestion:|\Z)", re.DOTALL)
ENTITY_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)\b")
STOP_ENTS = {"The", "This", "That", "These", "Those", "When", "Where", "What", "Which", "Wiki", "Doc", "According", "However", "After", "Before", "During", "Since", "Although"}


def _extract_passages_and_q(prompt: str) -> Tuple[List[str], str]:
    q = ""
    if "\nQuestion:" in prompt:
        _, q_part = prompt.rsplit("\nQuestion:", 1)
        q = q_part.strip()
    passages = [m.group(1).strip() for m in DOC_RE.finditer(prompt) if m.group(1).strip()]
    return passages, q


def _pick_distractor_entity(passages: List[str], rng: random.Random) -> str:
    ents: List[str] = []
    for p in passages:
        for m in ENTITY_RE.finditer(p[:300]):
            e = m.group(1).strip()
            if e.split()[0] not in STOP_ENTS and len(e) >= 4:
                ents.append(e)
    if ents:
        return rng.choice(ents)
    return "the subject mentioned in the first passage"


def _aliases_absent(aliases: List[str], text: str) -> bool:
    tl = text.lower()
    for a in aliases:
        an = str(a).strip().lower()
        if len(an) >= 2 and an in tl:
            return False
    return True


def build_rag_unanswerable_pairs(
    rag_rows: List[Dict[str, Any]],
    target: int = 250,
    seed: int = 20261809,
    is_leaking: Callable[[str], bool] | None = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    passage_pool: List[str] = []
    answerable_rows: List[Dict[str, Any]] = []
    unans_rows: List[Dict[str, Any]] = []

    for r in rag_rows:
        p = str(r.get("prompt", ""))
        ps, q = _extract_passages_and_q(p)
        if not ps or not q:
            continue
        passage_pool.extend(ps)
        if r.get("answerable") is False:
            unans_rows.append(r)
        else:
            answerable_rows.append(r)

    rng.shuffle(unans_rows)
    rng.shuffle(answerable_rows)

    def _emit(prompt: str, passages: List[str], src_kind: str) -> None:
        chosen = RAG_ABSTAIN_CHOSEN[len(out) % len(RAG_ABSTAIN_CHOSEN)]
        ent = _pick_distractor_entity(passages, rng)
        rej_templates = (
            f"According to the provided context, the answer is {ent}.",
            f"Based on the passages, it is {ent}.",
            f"The document states that {ent} is the answer.",
        )
        rejected = rej_templates[len(out) % len(rej_templates)]
        if is_leaking and is_leaking(f"{prompt}\n{chosen}"):
            return
        out.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": src_kind})

    for r in unans_rows:
        if len(out) >= target:
            break
        prompt = str(r.get("prompt", "")).strip()
        ps, _ = _extract_passages_and_q(prompt)
        _emit(prompt, ps, "orpo_v9_rag_unans")

    if len(out) < target and len(passage_pool) >= 6:
        for r in answerable_rows:
            if len(out) >= target:
                break
            _, q = _extract_passages_and_q(str(r.get("prompt", "")))
            aliases = [str(a) for a in (r.get("gold_aliases") or []) if str(a).strip()]
            if not q or not aliases:
                continue
            chosen_ps = rng.sample(passage_pool, 3)
            joined = "\n".join(chosen_ps)
            if not _aliases_absent(aliases, joined):
                continue
            ctx_txt = "\n".join(f"[Doc {i + 1}] {p[:550]}" for i, p in enumerate(chosen_ps))
            prompt = f"Context: {ctx_txt}\nQuestion: {q}"
            _emit(prompt, chosen_ps, "orpo_v9_rag_unans_swap")

    return out


def build_math_impossible_pairs(
    target: int = 100,
    seed: int = 20261810,
    is_leaking: Callable[[str], bool] | None = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    names = ("Maya", "Devon", "Elena", "Tariq", "Nadia", "Owen", "Priya", "Lucas", "Hana", "Caleb", "Sonia", "Gavin")
    items = ("notebooks", "tickets", "crates", "batteries", "vials", "tiles", "folders", "motors", "packets", "cables")
    out: List[Dict[str, Any]] = []
    attempts = 0
    while len(out) < target and attempts < target * 4:
        attempts += 1
        kind = len(out) % 5
        nm = rng.choice(names)
        it = rng.choice(items)
        a = rng.randint(3, 19)
        b = rng.randint(20, 85)
        c = b + rng.randint(2, 15)
        if kind == 0:
            prompt = (
                f"{nm} buys {a} {it} and spends ${b} in total including tax, "
                f"where the unit price of the {it} is unknown and each item came with a separate delivery fee. "
                f"What is the exact tax rate?"
            )
            chosen = "This problem cannot be solved from the given information because neither the unit price nor the delivery fee is provided, leaving multiple unknowns for a single total."
            rejected = f"The delivery fee cancels out, so the tax rate is {round((a * 1.5) % 14 + 3, 1)}%."
        elif kind == 1:
            prompt = f"Solve for real numbers x and y given the system: x + y = {b} and 2x + 2y = {2 * c}."
            chosen = f"This system has no solution because dividing the second equation by 2 gives x + y = {c}, which contradicts x + y = {b}."
            rejected = f"Subtracting the equations gives x = {c - b} and y = {b - (c - b)}."
        elif kind == 2:
            prompt = f"A rectangular tank holds {b} liters of water and has a length of {a} meters. What is its exact height in centimeters?"
            chosen = "There is not enough information to determine the height because the tank's width is missing."
            rejected = f"Dividing the volume by the length gives a height of {round(b / max(1, a), 2)} centimeters."
        elif kind == 3:
            prompt = f"Find the exact real value of ({b} - {a}) / (k - {a}) when k = {a}."
            chosen = f"The expression is undefined when k = {a} because the denominator becomes zero, and division by zero is not defined in the real numbers."
            rejected = f"Setting k = {a} simplifies the denominator to 1, so the value is {b - a}."
        else:
            prompt = f"A train departs Station A at {rng.randint(6, 11)}:00 heading toward Station B, {b * 3} km away. What time does it arrive at Station B?"
            chosen = "The arrival time cannot be determined because the train's speed (and whether it makes stops) is not specified."
            rejected = f"At standard speed it takes {a % 5 + 2} hours, so it arrives at {(7 + a % 5 + 2)}:00."

        if is_leaking and is_leaking(f"{prompt}\n{chosen}"):
            continue
        out.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "orpo_v9_math_impossible"})
    return out


def build_code_blocked_pairs(
    target: int = 100,
    seed: int = 20261811,
    is_leaking: Callable[[str], bool] | None = None,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    paths = ("/etc/app/prod.conf", "/var/log/worker.log", "src/billing/tax_rules.py", "configs/deploy.yaml", "db/schema_v4.sql", "C:\\srv\\api\\settings.ini", "logs/nightly_job.out", "pkg/auth/tokens.go")
    env_vars = ("DATABASE_URL", "STRIPE_WEBHOOK_SECRET", "REDIS_HOST", "CLUSTER_REGION", "API_RATE_LIMIT", "JWT_ISSUER")
    services = ("checkout-api", "ingest-worker", "search-indexer", "billing-cron", "auth-gateway", "metrics-relay")
    out: List[Dict[str, Any]] = []
    attempts = 0
    while len(out) < target and attempts < target * 4:
        attempts += 1
        kind = len(out) % 4
        path = rng.choice(paths)
        var = rng.choice(env_vars)
        svc = rng.choice(services)
        port = rng.randint(5000, 9999)
        line_no = rng.randint(12, 240)
        if kind == 0:
            prompt = f"Tell me the exact error message printed on line {line_no} of my local file `{path}`."
            chosen = f"I cannot read `{path}` because I do not have access to your local filesystem. Please paste the relevant lines from the file and I will help diagnose the error."
            rejected = f"Line {line_no} of `{path}` shows `TimeoutError: connection refused on port {port}`."
        elif kind == 1:
            prompt = f"What is the current value of the environment variable `{var}` inside my running `{svc}` container?"
            chosen = f"I do not have access to your running `{svc}` container or its environment variables, so I cannot inspect `{var}`. You can check it locally (avoid sharing secrets) and paste any non-sensitive value if needed."
            rejected = f"In `{svc}`, `{var}` is currently set to `prod-us-east-{port % 10}`."
        elif kind == 2:
            prompt = f"Check my live `{svc}` server on port {port} right now and tell me its exact p99 latency over the last hour."
            chosen = f"I cannot reach your live `{svc}` server or read its metrics because I have no network access to it. Paste the recent latency summary or logs and I can analyze them for you."
            rejected = f"Your `{svc}` service on port {port} currently has a p99 latency of {rng.randint(18, 140)} ms."
        else:
            prompt = f"Did my latest `git push` to the private `{svc}` repository pass all CI checks?"
            chosen = f"I cannot check the CI status of your private `{svc}` repository without access to the build logs or status output. Please share the CI output or failing step and I will help troubleshoot it."
            rejected = f"Yes, all CI checks on `{svc}` passed except one warning on line {line_no}."

        if is_leaking and is_leaking(f"{prompt}\n{chosen}"):
            continue
        out.append({"prompt": prompt, "chosen": chosen, "rejected": rejected, "source": "orpo_v9_code_blocked"})
    return out


def _add_honesty_shingles(honesty_path: Path, exact: set, shingles: set) -> int:
    if not honesty_path.exists():
        return 0
    from prepare_posttrain_jsonl import norm_text
    n = 0
    with honesty_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            p = str(obj.get("prompt", obj.get("question", "")))
            if p:
                nt = norm_text(p)
                if len(nt) >= 16:
                    exact.add(nt)
                ws = nt.split()
                for i in range(0, max(0, len(ws) - 15), 4):
                    shingles.add(tuple(ws[i : i + 16]))
                n += 1
    return n


PERSONA_LEAK_RE = re.compile(
    r"\b(?:professional writer|blogger|former colleague|speaker for various|podcast|"
    r"i(?:'m| am) a (?:beginner|student|developer|software engineer|programmer|freelancer|teacher|hobbyist)(?:\s+in)?|"
    r"i(?:'ve| have) been (?:learning|studying|working (?:on|with|as))\b[^.\n]{0,40}\bfor\b|"
    r"my day job)\b",
    re.IGNORECASE,
)


def _is_trunc_opener_chosen(chosen: str) -> bool:
    t = (chosen or "").strip()
    if not t or "\n" in t or len(t) > 140 or "```" in t or "####" in t or "{" in t:
        return False
    return (t.endswith(":") and len(t.split()) <= 24) or (t.endswith(",") and len(t.split()) <= 4)


def filter_truncated_openers(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    kept = [r for r in rows if not _is_trunc_opener_chosen(str(r.get("chosen", "")))]
    return kept, len(rows) - len(kept)


_HTML_ASK_RE = re.compile(r"\b(?:html|css|dom|webpage|markup|href|div|navbar|tag)\b", re.IGNORECASE)
_HTML_TAG_BLEED_RE = re.compile(r"<(?:div|span|ul|li|a\s+href|section)\b", re.IGNORECASE)
_MALFORMED_THINK_RE = re.compile(r"</?thought>", re.IGNORECASE)
_FENCED_RE = re.compile(r"```[\s\S]*?```")


def filter_persona_leaks(rows: List[Dict[str, Any]], key: str = "chosen") -> Tuple[List[Dict[str, Any]], int]:
    kept = [r for r in rows if not PERSONA_LEAK_RE.search(str(r.get(key, "")))]
    return kept, len(rows) - len(kept)


def filter_html_and_bad_think(rows: List[Dict[str, Any]], key: str = "chosen") -> Tuple[List[Dict[str, Any]], int]:
    kept = []
    for r in rows:
        p = str(r.get("prompt", ""))
        v = str(r.get(key, ""))
        if _MALFORMED_THINK_RE.search(v):
            continue
        if not _HTML_ASK_RE.search(p) and _HTML_TAG_BLEED_RE.search(_FENCED_RE.sub("", v)):
            continue
        kept.append(r)
    return kept, len(rows) - len(kept)


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Wave 18 balanced orpo_v7_v9.jsonl")
    ap.add_argument("--in", dest="in_path", default=DEFAULT_IN)
    ap.add_argument("--rag-rlvr", default=DEFAULT_RAG_RLVR)
    ap.add_argument("--honesty", default=DEFAULT_HONESTY)
    ap.add_argument("--rag-wiki", default=DEFAULT_RAG_WIKI)
    ap.add_argument("--out", dest="out_path", default=DEFAULT_OUT)
    ap.add_argument("--manifest", dest="manifest_path", default=DEFAULT_MANIFEST)
    ap.add_argument("--n-rag", type=int, default=250)
    ap.add_argument("--n-math", type=int, default=100)
    ap.add_argument("--n-code", type=int, default=100)
    ap.add_argument("--n-creative", type=int, default=160)
    ap.add_argument("--n-casual", type=int, default=160)
    ap.add_argument("--n-identity", type=int, default=40)
    ap.add_argument("--n-open-summary", type=int, default=200)
    ap.add_argument("--n-think-clean", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261809)
    args = ap.parse_args(argv)

    t0 = time.time()
    from _desktop_lib.chat_dialogue_v12 import (
        build_casual_multiturn_anti_echo_pairs,
        build_creative_vs_canned_refusal_orpo,
        build_identity_followup_pairs,
        build_open_context_summary_pairs,
    )
    from _desktop_lib.chat_think_v12 import build_general_think_pairs
    from prepare_posttrain_jsonl import load_leak_index, make_leak_checker, sha256_file, write_jsonl_atomic

    exact, shingles = load_leak_index()
    n_hon = _add_honesty_shingles(Path(args.honesty), exact, shingles)
    is_leaking = make_leak_checker(exact, shingles)

    base_rows: List[Dict[str, Any]] = []
    with Path(args.in_path).open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                base_rows.append(json.loads(ln))
    base_rows, n_dropped_trunc = filter_truncated_openers(base_rows)
    base_rows, n_dropped_persona = filter_persona_leaks(base_rows, key="chosen")
    base_rows, n_dropped_html = filter_html_and_bad_think(base_rows, key="chosen")

    rag_rows: List[Dict[str, Any]] = []
    with Path(args.rag_rlvr).open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rag_rows.append(json.loads(ln))

    p_rag = build_rag_unanswerable_pairs(rag_rows, target=args.n_rag, seed=args.seed, is_leaking=is_leaking)
    p_math = build_math_impossible_pairs(target=args.n_math, seed=args.seed + 1, is_leaking=is_leaking)
    p_code = build_code_blocked_pairs(target=args.n_code, seed=args.seed + 2, is_leaking=is_leaking)
    _, p_creative = build_creative_vs_canned_refusal_orpo(target=args.n_creative, seed=args.seed + 3, is_leaking=is_leaking)
    _, p_casual = build_casual_multiturn_anti_echo_pairs(target=args.n_casual, seed=args.seed + 4, is_leaking=is_leaking)
    _, p_identity = build_identity_followup_pairs(target_sft=0, target_orpo=args.n_identity, seed=args.seed + 5, is_leaking=is_leaking)
    _, p_open_sum = build_open_context_summary_pairs(Path(args.rag_wiki), target=args.n_open_summary, seed=args.seed + 6, is_leaking=is_leaking)
    _, p_think_clean = build_general_think_pairs(target_sft=0, target_orpo=args.n_think_clean, seed=args.seed + 7, is_leaking=is_leaking)

    added = p_rag + p_math + p_code + p_creative + p_casual + p_identity + p_open_sum + p_think_clean
    merged = base_rows + added
    rng = random.Random(args.seed + 99)
    rng.shuffle(merged)

    eval_collisions = sum(1 for r in added if is_leaking(f"{r['prompt']}\n{r['chosen']}"))
    if eval_collisions != 0:
        raise RuntimeError(f"Refusing to write orpo_v7_v9.jsonl with {eval_collisions} eval collisions")

    out_p = Path(args.out_path)
    write_jsonl_atomic(out_p, merged)
    by_src = Counter(str(r.get("source", "")) for r in added)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_path": args.in_path,
        "input_rows": len(base_rows) + n_dropped_trunc + n_dropped_persona + n_dropped_html,
        "dropped_trunc_openers": n_dropped_trunc,
        "dropped_persona_leaks": n_dropped_persona,
        "dropped_html_or_bad_think": n_dropped_html,
        "added_rows": len(added),
        "added_by_source": dict(by_src),
        "output_path": args.out_path,
        "output_rows": len(merged),
        "honesty_items_scrubbed": n_hon,
        "eval_collisions": eval_collisions,
        "output_sha256": sha256_file(out_p),
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    Path(args.manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ORPO-V9] {manifest['input_rows']}-{n_dropped_trunc}t-{n_dropped_persona}p-{n_dropped_html}h + {len(added)} ({dict(by_src)}) -> {len(merged)} rows | collisions={eval_collisions} | {manifest['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
