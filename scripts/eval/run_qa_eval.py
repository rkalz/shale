#!/usr/bin/env python3
"""Evaluate Shale on strictly held-out QA, multi-doc RAG, and multi-turn QA sets.

CPU-safe by default (--backend avx2_vnni; rejects GPU backends unless --allow-gpu).
Tasks: nq_open, hotpot_distractor, coqa_multiturn
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import string
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GPU_BACKENDS = {"rdna3", "rdna3_burst", "vulkan", "d3d12", "gpu", "gt740m", "mega", "hd4000", "hd4000_mega"}
REFUSAL_RE = re.compile(
    r"(provided context does not|not enough information|cannot answer|"
    r"does not mention|not mentioned in the|context doesn'?t contain)",
    re.IGNORECASE,
)
ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def to_bin_path(path_str: str, is_win_exe: bool) -> str:
    if not is_win_exe:
        return path_str
    m = re.match(r"^/mnt/([a-zA-Z])/(.*)$", path_str)
    if m:
        return f"{m.group(1).upper()}:\\" + m.group(2).replace("/", "\\")
    return path_str


def norm_ans(text: str) -> str:
    s = (text or "").lower().translate(PUNCT_TABLE)
    s = ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    pt = norm_ans(pred).split()
    gt = norm_ans(gold).split()
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    common = collections.Counter(pt) & collections.Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec = same / len(pt)
    rec = same / len(gt)
    return 2.0 * prec * rec / (prec + rec)


def contains_alias(haystack: str, alias: str) -> bool:
    nh = norm_ans(haystack)
    na = norm_ans(alias)
    if not nh or not na:
        return False
    return f" {na} " in f" {nh} "


def grade_answer(pred: str, gold_aliases: List[str]) -> Dict[str, Any]:
    np = norm_ans(pred)
    em = 0.0
    best_f1 = 0.0
    cont = 0.0
    for g in gold_aliases:
        ng = norm_ans(g)
        if ng and np == ng:
            em = 1.0
        f1 = token_f1(pred, g)
        if f1 > best_f1:
            best_f1 = f1
        if ng and contains_alias(pred, g):
            cont = 1.0
    return {
        "em": em,
        "f1": round(best_f1, 4),
        "contains": cont,
        "is_refusal": bool(REFUSAL_RE.search(pred or "")),
    }


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_generate_reply_and_ctx(raw: str, eff_prompt: str, chat_fmt: bool, use_rag: bool) -> Tuple[str, str]:
    txt = raw.replace("\r\n", "\n")
    st_pos = txt.rfind("[STATS]")
    end_r = st_pos if st_pos != -1 else len(txt)
    body = txt[:end_r]

    ctx_text = ""
    if use_rag:
        cpos = body.find("Context: ")
        if cpos != -1:
            qpos = body.find("\nQuestion:", cpos)
            if qpos != -1:
                ctx_text = body[cpos + 9 : qpos]

    reply = ""
    p_pos = body.find(eff_prompt)
    match_end = p_pos + len(eff_prompt) if p_pos != -1 else -1
    if match_end == -1 and use_rag:
        last_line = eff_prompt.split("\nUser: ")[-1]
        qt = "\nQuestion: " + last_line
        q_pos = body.rfind(qt)
        if q_pos != -1:
            match_end = q_pos + len(qt)

    if match_end != -1:
        s0 = match_end
        if chat_fmt:
            for sfx in ("\nAssistant:", "<|im_end|>\n<|im_start|>assistant\n", "</s>\n<|assistant|>\n"):
                if body.startswith(sfx, s0):
                    s0 += len(sfx)
                    if sfx.startswith("\n") and s0 < len(body) and body[s0] == " ":
                        s0 += 1
                    break
        reply = body[s0:]
    else:
        ap = body.rfind("\nAssistant:")
        if ap != -1:
            s0 = ap + 11
            if s0 < len(body) and body[s0] == " ":
                s0 += 1
            reply = body[s0:]
        else:
            reply = body
    return reply.strip(), ctx_text.strip()


def invoke_generate(
    args: argparse.Namespace,
    is_win_exe: bool,
    prompt: str,
    rag_query: Optional[str] = None,
    use_rag: bool = False,
) -> Tuple[str, str]:
    cmd = [
        args.shale,
        "--generate",
        to_bin_path(args.model, is_win_exe),
        to_bin_path(args.bpe, is_win_exe),
        "--backend", args.backend,
        "--kv", args.kv,
        "--chat-fmt" if args.chat_fmt else "--no-chat-fmt",
        "--tokens", str(args.tokens),
        "--temp", str(args.temp),
        "--no-repeat-ngram", str(args.no_repeat_ngram),
    ]
    if use_rag and args.rag:
        cmd += ["--rag", to_bin_path(args.rag, is_win_exe), "--rag-k", str(args.rag_k)]
        if rag_query:
            cmd += ["--rag-query", rag_query]
    cmd += ["--prompt", prompt]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"shale --generate failed (rc={proc.returncode}): {proc.stderr[:300]}")
    return extract_generate_reply_and_ctx(proc.stdout, prompt, args.chat_fmt, use_rag and bool(args.rag))


def invoke_gen_batch(args: argparse.Namespace, is_win_exe: bool, prompts: List[str], eval_dir: Path) -> List[str]:
    clean_p = [p.replace("\t", " ").replace("\r", "").replace("\n", "\\n") for p in prompts]
    tmp_parent = str(eval_dir) if (is_win_exe and str(eval_dir).startswith("/mnt/")) else None
    with tempfile.TemporaryDirectory(prefix="shale_qa_", dir=tmp_parent) as td:
        in_p = Path(td) / "in.tsv"
        out_p = Path(td) / "out.tsv"
        in_p.write_text("\n".join(f"item_{i}\t{cp}" for i, cp in enumerate(clean_p)) + "\n", encoding="utf-8")
        cmd = [
            args.shale,
            "--gen-batch",
            to_bin_path(args.model, is_win_exe),
            to_bin_path(args.bpe, is_win_exe),
            to_bin_path(str(in_p), is_win_exe),
            to_bin_path(str(out_p), is_win_exe),
            "--backend", args.backend,
            "--tokens", str(args.tokens),
            "--temp", str(args.temp),
        ]
        if args.chat_fmt:
            cmd.append("--chat-fmt")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
        if proc.returncode != 0 or not out_p.exists():
            raise RuntimeError(f"shale --gen-batch failed (rc={proc.returncode}): {proc.stderr[:300]}")
        preds = [""] * len(prompts)
        for line in out_p.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split("\t", 2)
            if len(parts) == 3 and parts[0].startswith("item_"):
                idx = int(parts[0].split("_")[1])
                if 0 <= idx < len(preds):
                    preds[idx] = parts[2].replace("\\n", "\n").replace("\\t", "\t").strip()
        return preds


def summarize_grades(records: List[Dict[str, Any]], grounded: bool) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}
    out: Dict[str, Any] = {
        "n": n,
        "em": round(sum(r["em"] for r in records) / n, 4),
        "f1": round(sum(r["f1"] for r in records) / n, 4),
        "contains": round(sum(r["contains"] for r in records) / n, 4),
        "refusal_rate": round(sum(1.0 for r in records if r["is_refusal"]) / n, 4),
    }
    if grounded:
        out["false_refusal_rate"] = out["refusal_rate"]
    else:
        hits = [r for r in records if r.get("rag_hit")]
        if hits:
            out["rag_recall"] = round(len(hits) / n, 4)
            out["false_refusal_given_hit"] = round(sum(1.0 for r in hits if r["is_refusal"]) / len(hits), 4)
        else:
            out["rag_recall"] = 0.0 if any("rag_hit" in r for r in records) else None
    return out


def eval_nq_open(args: argparse.Namespace, is_win_exe: bool, eval_dir: Path) -> Dict[str, Any]:
    rows = load_jsonl(eval_dir / "nq_open_val_200.jsonl")
    if args.max_items > 0:
        rows = rows[: args.max_items]
    use_rag = bool(args.rag)
    records: List[Dict[str, Any]] = []
    if use_rag:
        for row in rows:
            pred, ctx = invoke_generate(args, is_win_exe, row["question"], use_rag=True)
            g = grade_answer(pred, row["answers"])
            rag_hit = any(contains_alias(ctx, a) for a in row["answers"]) if ctx else False
            records.append({"id": row["id"], "question": row["question"], "pred": pred, "answers": row["answers"], "rag_hit": rag_hit, **g})
    else:
        preds = invoke_gen_batch(args, is_win_exe, [r["question"] for r in rows], eval_dir)
        for row, pred in zip(rows, preds):
            g = grade_answer(pred, row["answers"])
            records.append({"id": row["id"], "question": row["question"], "pred": pred, "answers": row["answers"], **g})
    return {"summary": summarize_grades(records, grounded=False), "records": records}


def eval_hotpot(args: argparse.Namespace, is_win_exe: bool, eval_dir: Path) -> Dict[str, Any]:
    rows = load_jsonl(eval_dir / "hotpot_distractor_val_150.jsonl")
    if args.max_items > 0:
        rows = rows[: args.max_items]
    prompts = [f"Context: {r['context']}\nQuestion: {r['question']}" for r in rows]
    preds = invoke_gen_batch(args, is_win_exe, prompts, eval_dir)
    records: List[Dict[str, Any]] = []
    for row, pred in zip(rows, preds):
        g = grade_answer(pred, row["answers"])
        records.append({"id": row["id"], "question": row["question"], "pred": pred, "answers": row["answers"], **g})
    return {"summary": summarize_grades(records, grounded=True), "records": records}


def eval_coqa(args: argparse.Namespace, is_win_exe: bool, eval_dir: Path) -> Dict[str, Any]:
    convs = load_jsonl(eval_dir / "coqa_multiturn_val_150.jsonl")
    if args.max_convs > 0:
        convs = convs[: args.max_convs]
    records: List[Dict[str, Any]] = []
    for conv in convs:
        history_parts: List[str] = []
        for idx, turn in enumerate(conv["turns"]):
            q = turn["question"]
            if idx == 0:
                prompt = f"Context: {conv['story']}\nQuestion: {q}"
            else:
                prompt = "\n".join(history_parts) + f"\nUser: {q}"
            pred, _ = invoke_generate(args, is_win_exe, prompt, use_rag=False)
            g = grade_answer(pred, turn["answers"])
            records.append({"id": conv["id"], "turn": turn["turn"], "question": q, "pred": pred, "answers": turn["answers"], **g})
            if idx == 0:
                history_parts.append(f"Context: {conv['story']}\nQuestion: {q}")
            else:
                history_parts.append(f"User: {q}")
            history_parts.append(f"Assistant: {pred}")
    t1 = [r for r in records if r["turn"] == 1]
    follow = [r for r in records if r["turn"] > 1]
    summary = summarize_grades(records, grounded=True)
    summary["turn1"] = summarize_grades(t1, grounded=True)
    summary["followup"] = summarize_grades(follow, grounded=True)
    return {"summary": summary, "records": records}


def run_dry_run(eval_dir: Path) -> int:
    nq = load_jsonl(eval_dir / "nq_open_val_200.jsonl")
    hp = load_jsonl(eval_dir / "hotpot_distractor_val_150.jsonl")
    cq = load_jsonl(eval_dir / "coqa_multiturn_val_150.jsonl")
    cq_turns = sum(len(c["turns"]) for c in cq)
    assert len(nq) == 200, f"nq count {len(nq)}"
    assert len(hp) == 150, f"hotpot count {len(hp)}"
    assert len(cq) == 30 and cq_turns == 150, f"coqa count {len(cq)}/{cq_turns}"

    g_em = grade_answer("November 30, 2022", ["November 30, 2022"])
    assert g_em["em"] == 1.0 and g_em["f1"] == 1.0 and not g_em["is_refusal"]
    g_cont = grade_answer("ChatGPT was released on November 30, 2022 by OpenAI.", ["November 30, 2022"])
    assert g_cont["contains"] == 1.0 and g_cont["em"] == 0.0
    g_ref = grade_answer("The provided context does not contain enough information to answer that question.", ["Joe Biden"])
    assert g_ref["is_refusal"] is True and g_ref["contains"] == 0.0

    print(f"[DRY-RUN OK] nq_open={len(nq)} hotpot_distractor={len(hp)} coqa_multiturn={len(cq)} convs/{cq_turns} turns")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Run held-out QA/RAG/multi-turn evals on Shale.")
    ap.add_argument("--eval-dir", default="/mnt/f/shale-data/evals/qa")
    ap.add_argument("--tasks", default="nq_open,hotpot_distractor,coqa_multiturn")
    ap.add_argument("--shale", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--bpe", default="")
    ap.add_argument("--rag", default="")
    ap.add_argument("--rag-k", type=int, default=2)
    ap.add_argument("--backend", default="avx2_vnni")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--kv", default="fp32")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--no-repeat-ngram", type=int, default=4)
    ap.add_argument("--chat-fmt", action="store_true", default=True)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--max-convs", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    if args.dry_run:
        return run_dry_run(eval_dir)
    if args.backend in GPU_BACKENDS and not args.allow_gpu:
        raise SystemExit(f"Refusing GPU backend '{args.backend}' without --allow-gpu.")
    if not (args.shale and args.model and args.bpe):
        raise SystemExit("--shale, --model, and --bpe are required unless --dry-run is set.")

    is_win_exe = args.shale.lower().endswith(".exe")
    t0 = time.time()
    results: Dict[str, Any] = {}
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        if task == "nq_open":
            results[task] = eval_nq_open(args, is_win_exe, eval_dir)
        elif task == "hotpot_distractor":
            results[task] = eval_hotpot(args, is_win_exe, eval_dir)
        elif task == "coqa_multiturn":
            results[task] = eval_coqa(args, is_win_exe, eval_dir)
        else:
            raise SystemExit(f"Unknown task: {task}")
        print(f"[{task}] {json.dumps(results[task]['summary'])}", flush=True)

    payload = {
        "model": args.model,
        "backend": args.backend,
        "rag": args.rag or None,
        "rag_k": args.rag_k if args.rag else 0,
        "elapsed_sec": round(time.time() - t0, 2),
        "tasks": results,
    }
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[SAVED] {op}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
