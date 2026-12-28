#!/usr/bin/env python3
"""Build Wave 13 CPU-only evaluation, RAG, SFT v2, and verifiable ORPO packs on F:\\shale-data.

Outputs (bounded disk I/O; zero GPU touch; safe to run while v7 Stage 1 trains):
  - F:\\shale-data\\v7\\val_v7_balanced.txt           (~516 KB, 9-domain proportional validation)
  - F:\\shale-data\\v7\\eval\\moe_probes_v7.tsv      (22 fine-grained human sub-domain probes)
  - F:\\shale-data\\rag_*.txt                        (Dec-2026 Wikipedia, SE, STEM, How-To, Shale docs)
  - F:\\shale-data\\v7\\sft\\sft_code_v7_exec.txt    (MBPP train + no_robots + AST Python + multi-lang + code Q&A)
  - F:\\shale-data\\v7\\sft\\sft_math_v7_clean.txt   (tag-stripped GSM8K + AQuA-RAT + clean SE math)
  - F:\\shale-data\\v7\\sft\\sft_v7_balanced_v2.txt  (balanced ~60K human SFT v2 mix)
  - F:\\shale-data\\v7\\orpo_v7.txt                  (~20K generalist + verifiable math/code/RC ORPO pairs)
  - F:\\shale-data\\v7\\wave13_data_manifest.json    (counts, byte sizes, SHA-256 hashes, leakage check)
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from _desktop_lib.post_eval_sources import (  # noqa: E402, F401
    build_aqua_rat_pairs,
    build_rag_packs,
    extract_clean_para,
    extract_multilang_doc_pairs,
    extract_python_docstring_pairs,
    load_mbpp_train_anchors,
    write_rag_pack,
)
from _desktop_lib.post_eval_val import (  # noqa: E402, F401
    AQUA_URL,
    AUTOGEN_RE,
    CALC_TAG_RE,
    DATA_DIR,
    DOM_DIR,
    EVALS_DIR,
    EVAL_V7_DIR,
    GEO_STUB_RE,
    PYDEPS,
    RAW_ADDON,
    RAW_DIR,
    REFUSAL_RE,
    REPO_ROOT,
    RLVR_DIR,
    SFT_DIR,
    V,
    V7_DIR,
    VAL_TARGETS_KB,
    build_balanced_val,
    build_moe_probes,
    load_eval_exclusions,
    norm_code,
    norm_key,
    norm_prose,
    read_head_docs,
    read_tail_docs,
    sample_stack_json_snippets,
    sha256_file,
)


def read_sft_blocks(path: Path, max_bytes: int = 50_000_000) -> List[str]:
    if not path.exists():
        return []
    with path.open("rb") as f:
        raw = f.read(max_bytes).decode("utf-8", errors="ignore").replace("\r", "")
    return [b.strip() for b in raw.split("\n\n") if b.strip()]


def build_post_packs(
    rng: random.Random, excl_mbpp: Set[str], excl_gsm: Set[str]
) -> Tuple[Dict[str, object], Dict[str, object]]:
    import pyarrow.parquet as pq

    mbpp_sft, mbpp_orpo = load_mbpp_train_anchors(excl_mbpp)
    py_sft, py_orpo = extract_python_docstring_pairs(7500, rng, excl_mbpp)
    ml_sft = extract_multilang_doc_pairs(3000, rng)

    nr_code: List[str] = []
    if (RAW_DIR / "sft_no_robots.parquet").exists():
        tbl = pq.read_table(RAW_DIR / "sft_no_robots.parquet", columns=["messages", "category"])
        for msgs, cat in zip(tbl.column("messages").to_pylist(), tbl.column("category").to_pylist()):
            if "cod" not in str(cat or "").lower() or not msgs or len(msgs) < 2:
                continue
            u, a = "", ""
            for m in msgs:
                if (m.get("role") or "") == "user" and not u:
                    u = norm_prose(m.get("content", ""))
                elif (m.get("role") or "") == "assistant" and u and not a:
                    a = norm_code(m.get("content", ""))
            if u and a and len(u) + len(a) <= 2400 and not REFUSAL_RE.search(a):
                nr_code.append(f"User: {u}\nAssistant: {a}")

    old_code = read_sft_blocks(SFT_DIR / "sft_code.txt", 45_000_000)
    code_qa = [
        b for b in old_code
        if "Assistant:" in b and len(b) <= 2300 and ("```" in b or "def " in b or "int " in b or "fn " in b or "function " in b)
    ]
    rng.shuffle(code_qa)
    code_qa = code_qa[:6000]

    all_code = mbpp_sft + nr_code + py_sft + ml_sft + code_qa
    rng.shuffle(all_code)
    code_out = SFT_DIR / "sft_code_v7_exec.txt"
    with code_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(all_code) + "\n")
    print(f"[SFT-C] Wrote {code_out.name}: {len(all_code)} pairs (mbpp={len(mbpp_sft)}, nr={len(nr_code)}, py_ast={len(py_sft)}, ml={len(ml_sft)}, qa={len(code_qa)})", flush=True)

    gsm_sft: List[str] = []
    gsm_orpo: List[Tuple[str, str, str]] = []
    gsm_pq = RAW_DIR / "sft_gsm8k.parquet"
    gsm_skipped = 0
    if gsm_pq.exists():
        tbl = pq.read_table(gsm_pq, columns=["question", "answer"])
        for q_raw, a_raw in zip(tbl.column("question").to_pylist(), tbl.column("answer").to_pylist()):
            q = norm_prose(str(q_raw or ""))
            if norm_key(q) in excl_gsm:
                gsm_skipped += 1
                continue
            a_clean = norm_prose(CALC_TAG_RE.sub("", str(a_raw or "")))
            if not q or not a_clean or len(q) + len(a_clean) > 2200:
                continue
            gsm_sft.append(f"User: Solve this math word problem step by step and end with '#### <number>'.\n\n{q}\nAssistant: {a_clean}")
            if len(gsm_orpo) < 4000 and "####" in a_clean:
                gold = a_clean.rsplit("####", 1)[1].strip()
                rew_ok, _, is_ok = V.verify_gsm8k(a_clean, gold)
                if is_ok and rew_ok >= 1.0:
                    bad_num = "0" if gold != "0" else "42"
                    m_num = re.search(r"([+-]?\d+(?:\.\d+)?)", gold.replace(",", ""))
                    if m_num:
                        try:
                            val = float(m_num.group(1))
                            bad_num = str(int(val + 7)) if abs(val - round(val)) < 1e-6 else f"{val + 3.5:.2f}"
                        except Exception:
                            pass
                    bad_ans = f"Let me guess quickly without showing clear arithmetic steps: the result is probably around {bad_num}."
                    _, _, bad_ok = V.verify_gsm8k(bad_ans, gold)
                    if not bad_ok:
                        gsm_orpo.append((f"Solve this math word problem step by step and end with '#### <number>'.\n\n{q}", a_clean, bad_ans))

    aqua_sft = build_aqua_rat_pairs(8000, rng)
    old_math = read_sft_blocks(SFT_DIR / "sft_math.txt", 10_000_000)
    clean_old_math = []
    for b in old_math:
        b2 = CALC_TAG_RE.sub("", b).strip()
        if "Assistant:" in b2 and len(b2) <= 2200 and not REFUSAL_RE.search(b2):
            clean_old_math.append(b2)
    rng.shuffle(clean_old_math)
    all_math = gsm_sft + aqua_sft + clean_old_math[:4000]
    rng.shuffle(all_math)
    math_out = SFT_DIR / "sft_math_v7_clean.txt"
    with math_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(all_math) + "\n")
    print(f"[SFT-M] Wrote {math_out.name}: {len(all_math)} pairs (gsm8k={len(gsm_sft)}, skipped_test_overlap={gsm_skipped}, aqua={len(aqua_sft)}, se_math={min(4000, len(clean_old_math))})", flush=True)

    gen_blocks = read_sft_blocks(SFT_DIR / "sft_general.txt", 35_000_000)
    rc_blocks = read_sft_blocks(SFT_DIR / "sft_rc_science.txt", 25_000_000)
    writ_blocks = read_sft_blocks(SFT_DIR / "sft_writing.txt", 25_000_000)
    rng.shuffle(gen_blocks)
    rng.shuffle(rc_blocks)
    rng.shuffle(writ_blocks)

    replay_blocks: List[str] = []
    for dom in sorted(VAL_TARGETS_KB.keys()):
        docs = read_head_docs(DOM_DIR / f"{dom}.txt", 3_000_000, 260, 1500)
        rng.shuffle(docs)
        for d in docs[:450]:
            d = norm_prose(d)
            if 220 <= len(d) <= 1300:
                sp = d.find(". ")
                if 30 <= sp <= 240:
                    replay_blocks.append(f"User: Continue the following passage naturally:\n{d[:sp+1]}\nAssistant: {d[sp+2:].strip()}")

    bal_v2 = (
        gen_blocks[:14000]
        + rc_blocks[:8000]
        + all_code[:16000]
        + all_math[:13000]
        + writ_blocks[:5000]
        + replay_blocks[:4000]
    )
    bal_v2 = [re.sub(r"\n{2,}", "\n", b.strip()) for b in bal_v2 if "Assistant:" in b]
    rng.shuffle(bal_v2)
    bal_out = SFT_DIR / "sft_v7_balanced_v2.txt"
    with bal_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(bal_v2) + "\n")
    print(f"[SFT-V2] Wrote {bal_out.name}: {len(bal_v2)} pairs ({bal_out.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    uf_pq = DATA_DIR / "raw" / "ultrafeedback_train_prefs.parquet"
    uf_scored: List[Tuple[float, str]] = []
    if uf_pq.exists():
        pf = pq.read_table(uf_pq)
        cols = set(pf.column_names)
        prompts = pf["prompt"].to_pylist() if "prompt" in cols else [None] * pf.num_rows
        chosens = pf["chosen"].to_pylist()
        rejecteds = pf["rejected"].to_pylist()
        sc_w = pf["score_chosen"].to_pylist() if "score_chosen" in cols else [None] * pf.num_rows
        sc_l = pf["score_rejected"].to_pylist() if "score_rejected" in cols else [None] * pf.num_rows

        def msg_text(msgs, role):
            if msgs is None:
                return ""
            for m in msgs:
                if isinstance(m, dict) and m.get("role") == role:
                    return norm_prose(str(m.get("content", "")))
            return ""

        for i in range(pf.num_rows):
            p = norm_prose(str(prompts[i] or "")) or msg_text(chosens[i], "user")
            cw = msg_text(chosens[i], "assistant")
            cl = msg_text(rejecteds[i], "assistant")
            if not p or not cw or not cl or cw == cl:
                continue
            if len(p) < 12 or len(p) > 900 or len(cw) < 40 or len(cw) > 2000 or len(cl) < 20 or len(cl) > 2000:
                continue
            if len(p) + max(len(cw), len(cl)) > 2900 or REFUSAL_RE.search(cw):
                continue
            if "\nChosen:" in p or "\nRejected:" in p or "\nChosen:" in cl or "\nRejected:" in cw:
                continue
            sw, sl = sc_w[i], sc_l[i]
            if sw is not None and sl is not None and float(sw) < float(sl) + 0.5:
                continue
            uf_scored.append((float(sw or 0.0) - float(sl or 0.0), f"User: {p}\nChosen: {cw}\nRejected: {cl}"))
        uf_scored.sort(key=lambda x: x[0], reverse=True)
    uf_orpo = [x[1] for x in uf_scored[:13500]]

    def _collapse_nl(s: str) -> str:
        return re.sub(r"\n{2,}", "\n", s)

    verif_math_orpo = [
        f"User: {_collapse_nl(p)}\nChosen: {_collapse_nl(c)}\nRejected: {_collapse_nl(r)}"
        for p, c, r in gsm_orpo[:3500]
    ]
    code_pool = mbpp_orpo + py_orpo
    verif_code_orpo = [
        f"User: {_collapse_nl(p)}\nChosen: {_collapse_nl(c)}\nRejected: {_collapse_nl(r)}"
        for p, c, r in code_pool[:2000]
    ]

    rc_orpo: List[str] = []
    sq_pq = RAW_ADDON / "sft_squad_v2.parquet"
    if sq_pq.exists():
        tbl = pq.read_table(sq_pq, columns=["context", "question", "answers"])
        for ctx, q, ans in zip(tbl.column("context").to_pylist(), tbl.column("question").to_pylist(), tbl.column("answers").to_pylist()):
            if len(rc_orpo) >= 1000:
                break
            texts = (ans or {}).get("text") if isinstance(ans, dict) else []
            if texts:
                continue
            ctx_s = norm_prose(str(ctx or ""))
            q_s = norm_prose(str(q or ""))
            if not ctx_s or not q_s or len(ctx_s) > 1200:
                continue
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx_s) if len(s.strip()) >= 25]
            if not sents:
                continue
            bad = sents[0]
            good = "The provided context does not contain enough information to answer that question."
            rc_orpo.append(f"User: Context: {ctx_s}\nQuestion: {q_s}\nChosen: {good}\nRejected: {bad}")

    orpo_all = uf_orpo + verif_math_orpo + verif_code_orpo + rc_orpo
    clean_orpo = []
    for blk in orpo_all:
        blk = re.sub(r"\n{2,}", "\n", blk.strip())
        if blk.startswith("User:") and "\nChosen:" in blk and "\nRejected:" in blk:
            clean_orpo.append(blk)
    rng.shuffle(clean_orpo)
    orpo_out = V7_DIR / "orpo_v7.txt"
    with orpo_out.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(clean_orpo) + "\n")
    print(
        f"[ORPO]  Wrote {orpo_out.name}: {len(clean_orpo)} pairs "
        f"(uf={len(uf_orpo)}, math={len(verif_math_orpo)}, code={len(verif_code_orpo)}, rc_abstain={len(rc_orpo)})",
        flush=True,
    )

    sft_info = {
        "sft_code_v7_exec.txt": {"path": str(code_out), "pairs": len(all_code), "bytes": code_out.stat().st_size, "sha256": sha256_file(code_out)},
        "sft_math_v7_clean.txt": {"path": str(math_out), "pairs": len(all_math), "bytes": math_out.stat().st_size, "sha256": sha256_file(math_out)},
        "sft_v7_balanced_v2.txt": {"path": str(bal_out), "pairs": len(bal_v2), "bytes": bal_out.stat().st_size, "sha256": sha256_file(bal_out)},
    }
    orpo_info = {
        "path": str(orpo_out),
        "pairs": len(clean_orpo),
        "uf": len(uf_orpo),
        "math_verifiable": len(verif_math_orpo),
        "code_verifiable": len(verif_code_orpo),
        "rc_abstention": len(rc_orpo),
        "bytes": orpo_out.stat().st_size,
        "sha256": sha256_file(orpo_out),
    }
    return sft_info, orpo_info


def main() -> int:
    t0 = time.time()
    rng = random.Random(202613)
    excl_mbpp, excl_gsm = load_eval_exclusions()
    print(f"[GUARD] Zero-leakage exclusions loaded: mbpp_test={len(excl_mbpp)}, gsm8k_test={len(excl_gsm)}", flush=True)

    manifest: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "leakage_exclusions": {"mbpp_test": len(excl_mbpp), "gsm8k_test": len(excl_gsm)},
    }
    manifest["val_v7_balanced"] = build_balanced_val(rng)
    manifest["moe_probes_v7"] = build_moe_probes(rng)
    manifest["rag_packs"] = build_rag_packs(rng)
    sft_info, orpo_info = build_post_packs(rng, excl_mbpp, excl_gsm)
    manifest["sft_v2"] = sft_info
    manifest["orpo_v7"] = orpo_info

    math_txt = (SFT_DIR / "sft_math_v7_clean.txt").read_text(encoding="utf-8")
    n_tags = len(CALC_TAG_RE.findall(math_txt))
    manifest["gsm8k_calc_tags_remaining"] = n_tags
    if n_tags != 0:
        raise RuntimeError(f"Found {n_tags} leftover <<...>> calculator tags in sft_math_v7_clean.txt")

    mp = V7_DIR / "wave13_data_manifest.json"
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE]  Wave 13 CPU data packs staged in {time.time() - t0:.1f}s -> {mp}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
