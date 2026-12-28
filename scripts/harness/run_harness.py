#!/usr/bin/env python3
"""End-to-end multi-turn edit-repair CLI harness talking to `shale --serve`."""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.client import ShaleClient  # noqa: E402
from harness.context_packer import pack_context  # noqa: E402
from harness.patcher import apply_patch_blocks  # noqa: E402
from harness.verifier import CandidateResult, verify_candidates_parallel  # noqa: E402

SYSTEM_PROMPT = (
    "You are a precise code editing assistant. Output minimal SEARCH/REPLACE patches only:\n"
    "File: <relative/path>\n"
    "<<<<<<< SEARCH\n"
    "<exact existing lines>\n"
    "=======\n"
    "<replacement lines>\n"
    ">>>>>>> REPLACE"
)


def _preview_diff(repo_root: Path, res: CandidateResult) -> str:
    lines: List[str] = []
    for blk in res.blocks:
        lines.extend(
            difflib.unified_diff(
                blk.search.splitlines(),
                blk.replace.splitlines(),
                fromfile=f"a/{blk.path}",
                tofile=f"b/{blk.path}",
                lineterm="",
            )
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Shale multi-turn coding harness (Milestone 1)")
    ap.add_argument("--repo", required=True, help="Target git repository root")
    ap.add_argument("--task", required=True, help="Coding task or bug description")
    ap.add_argument("--test-cmd", required=True, help="Build/test verification command")
    ap.add_argument("--files", default="", help="Comma-separated target relative file paths")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="shale --serve base URL")
    ap.add_argument("--n", type=int, default=4, help="Parallel candidate count (1..8)")
    ap.add_argument("--max-turns", type=int, default=3, help="Max edit-repair turns")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.4)
    ap.add_argument("--budget-chars", type=int, default=10000)
    ap.add_argument("--timeout-sec", type=float, default=60.0)
    ap.add_argument("--max-files", type=int, default=8)
    ap.add_argument("--max-diff-lines", type=int, default=400)
    ap.add_argument("--grammar", choices=["none", "search_replace", "json"], default="none", help="Optional server-side constrained grammar")
    ap.add_argument("--apply", action="store_true", help="Apply winning patch to --repo")
    args = ap.parse_args()

    repo = Path(args.repo).resolve()
    target_files = [f.strip() for f in args.files.split(",") if f.strip()]
    default_file: Optional[str] = target_files[0] if len(target_files) == 1 else None
    client = ShaleClient(args.server)

    health = client.health()
    print(f"[HARNESS] Connected to {args.server} | model={health.get('model')} backend={health.get('backend')} ctx={health.get('ctx')}")

    # Pack initial repo context ONCE and keep it unchanged across repair turns for LCP KV cache hits
    base_ctx = pack_context(repo, args.task, target_files=target_files, char_budget=args.budget_chars)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {args.task}\n\n{base_ctx}\n\nProduce the SEARCH/REPLACE patch."},
    ]

    for turn in range(1, args.max_turns + 1):
        print(f"\n[TURN {turn}/{args.max_turns}] Sampling n={args.n} candidates (temp={args.temp})...")
        resp = client.chat_completions(
            messages,
            max_tokens=args.max_tokens,
            temperature=args.temp if args.n > 1 else 0.0,
            n=max(1, min(8, args.n)),
            grammar=None if args.grammar == "none" else args.grammar,
        )
        stats = resp.get("shale_stats", {})
        print(
            f"  prefill={stats.get('prefill_tokens', '?')}tok "
            f"cached={stats.get('cached_prefix_tokens', '?')}tok "
            f"decode={stats.get('tok_per_sec', '?')} tok/s"
        )
        candidates = [str(ch["message"]["content"]) for ch in resp.get("choices", [])]
        results = verify_candidates_parallel(
            repo,
            candidates,
            args.test_cmd,
            default_file=default_file,
            timeout_sec=args.timeout_sec,
            max_files=args.max_files,
            max_diff_lines=args.max_diff_lines,
            max_workers=max(1, min(8, args.n)),
        )
        for r in results:
            print(f"  cand[{r.index}] stage={r.stage} files={r.applied_files} diff={r.diff_lines} tiers={r.match_tiers} ({r.elapsed_sec}s)")

        best = results[0]
        if best.passed:
            print(f"\n[PASS] Candidate {best.index} passed on turn {turn}!")
            print(_preview_diff(repo, best))
            if args.apply:
                ap_res = apply_patch_blocks(repo, best.blocks)
                if not ap_res.ok:
                    print(f"[APPLY-ERROR] {ap_res.diagnostics}", file=sys.stderr)
                    return 1
                print(f"[APPLIED] Updated {ap_res.applied_files}")
            return 0

        # Append compact failure diagnostic so the unchanged prefix stays KV-cached
        messages.append({"role": "assistant", "content": best.raw_output[:1200]})
        messages.append({
            "role": "user",
            "content": (
                f"Previous patch failed at stage '{best.stage}'. Diagnostic:\n"
                f"{best.error_summary[:1200]}\n\nFix the issue and output a corrected SEARCH/REPLACE patch."
            ),
        })

    print("\n[FAIL] No candidate passed within max_turns.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
