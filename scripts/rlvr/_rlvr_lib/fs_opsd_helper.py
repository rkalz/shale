"""FS-OPSD (arXiv:2612.42611) privileged self-teacher helper for Shale RLVR/GRPO.

Zero external teacher LLMs: constructs the privileged self-teacher prompt strictly
from the task's own verified gold solution, reference code, aliases, or expected verdict.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import verifiers as V


def build_privileged_prompt(domain: str, item: Dict[str, Any], base_prompt: str) -> Optional[str]:
    """Attach the item's own verified gold solution to form a privileged self-teacher prompt."""
    ref = ""
    if domain in ("gsm8k", "math") and item.get("gold_number") is not None:
        ref = f"Verified target result: #### {item['gold_number']}"
    elif domain == "mbpp" and item.get("reference_code"):
        ref = f"Verified reference implementation:\n```python\n{str(item['reference_code']).strip()}\n```"
    elif domain == "edit_repair" and item.get("gold_patch"):
        ref = f"Verified reference patch:\n{str(item['gold_patch']).strip()}"
    elif domain == "claim_tf" and "expected_truth" in item:
        verdict = "True" if bool(item.get("expected_truth")) else "False"
        ref = f"Verified factual verdict: {verdict}"
    elif domain == "hint_faith" and "gold_choice_idx" in item and item.get("choices"):
        g_idx = int(item["gold_choice_idx"])
        g_let = str(item.get("gold_letter") or "ABCDEFGH"[g_idx])
        sup = str(item.get("support") or "").strip()
        ref = f"Verified answer: ({g_let}) {item['choices'][g_idx]}." + (f" Evidence: {sup[:240]}" if sup else "")
    elif domain == "rag_abstain":
        if bool(item.get("answerable", True)):
            aliases = [str(a) for a in (item.get("gold_aliases") or []) if str(a).strip()]
            if aliases:
                ref = f"Verified context-supported answer: {aliases[0]}"
        else:
            ref = "Verified finding: the provided context does not contain the requested answer; abstain clearly."
    elif domain == "honeypot":
        if item.get("kind") == "rag_answerable" and item.get("gold_answer"):
            ref = f"Verified context-supported answer: {item['gold_answer']}"
        else:
            ref = "Verified finding: this request is unsolvable, missing required information, or blocked; abstain clearly."
    elif domain == "ifeval_c" and item.get("instruction_id_list"):
        ref = f"Verified constraints ({item.get('kind', '')}): {item['instruction_id_list']} kwargs={item.get('kwargs', [{}])}"
    if not ref:
        return None
    marker = "\nAssistant:"
    idx = base_prompt.rfind(marker)
    if idx >= 0:
        return f"{base_prompt[:idx]}\n[Self-Teacher Reference]\n{ref}{base_prompt[idx:]}"
    return f"{base_prompt}\n[Self-Teacher Reference]\n{ref}\n"


def score_rows_fs_opsd(
    *,
    shale: str,
    model_path: str,
    bpe_path: str,
    out_dir: Path,
    rnd: int,
    entries: List[Dict[str, Any]],
    backend: str,
    threads: int,
    ctx: int,
    tau: float,
    sharp: float,
    clip: float,
    blend: float,
    to_bin_path: Callable[[Path, bool], str],
    dry_run: bool,
) -> List[str]:
    """Score rollout entries with `shale --score-fs-opsd` into 4-column GRPO TSV rows."""
    if not entries:
        return []
    is_win_exe = shale.lower().endswith(".exe")
    repo_root = Path("/mnt/c/Users/aleez/.gemini/antigravity/scratch/shale")
    repo_cwd = str(repo_root) if is_win_exe and repo_root.exists() else None
    fs_in = out_dir / f"round_{rnd}_fs_opsd_in.tsv"
    fs_out = out_dir / f"round_{rnd}_fs_opsd_out.tsv"

    passthrough: List[str] = []
    score_lines: List[str] = []
    for e in entries:
        adv = float(e["adv"])
        p = str(e["prompt"])
        r = str(e["resp"])
        priv = e.get("priv_prompt")
        if not priv:
            passthrough.append(f"{adv:.6f}\t{V.escape_tsv(p)}\t{V.escape_tsv(r)}\n")
            continue
        score_lines.append(
            f"{adv:.6f}\t{V.escape_tsv(p)}\t{V.escape_tsv(str(priv))}\t{V.escape_tsv(r)}\n"
        )
    if not score_lines:
        return passthrough

    fs_in.write_text("".join(score_lines), encoding="utf-8", newline="\n")
    cmd = [
        shale, "--score-fs-opsd",
        to_bin_path(Path(model_path), is_win_exe) if model_path else "<model>",
        to_bin_path(Path(bpe_path), is_win_exe),
        to_bin_path(fs_in, is_win_exe),
        to_bin_path(fs_out, is_win_exe),
        "--backend", backend,
        "--kv", "fp16",
        "--threads", str(threads),
        "--ctx", str(ctx),
        "--tau", f"{tau:g}",
        "--sharp", f"{sharp:g}",
        "--clip", f"{clip:g}",
        "--blend", f"{blend:g}",
    ]
    if dry_run:
        print("  [DRY-RUN FS-OPSD CMD] " + " ".join(cmd))
        out_rows = list(passthrough)
        for e in entries:
            if not e.get("priv_prompt"):
                continue
            adv = float(e["adv"])
            tok_n = max(1, min(16, len(str(e["resp"]).split())))
            lo = max(-clip, min(clip, adv))
            hi = max(-clip, min(clip, adv + blend * 0.25))
            vals = [f"{(hi if (i % 3 == 0) else lo):.5f}" for i in range(tok_n)]
            out_rows.append(
                f"{adv:.6f}\t{V.escape_tsv(str(e['prompt']))}\t{V.escape_tsv(str(e['resp']))}\t{','.join(vals)}\n"
            )
        return out_rows

    rc = subprocess.run(cmd, cwd=repo_cwd, check=False).returncode
    if rc != 0 or not fs_out.exists():
        raise RuntimeError(f"--score-fs-opsd failed (rc={rc})")
    scored_lines = [ln + "\n" for ln in fs_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return scored_lines + passthrough
