"""Fuzzy 3-tier SEARCH/REPLACE patch parser and applier for Shale coding harness."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
BLOCK_RE = re.compile(
    r"(?:^|\n)(?:File:\s*|###\s+File:\s*|\*\*File:\*\*\s*)?`?([^\n`<]+?)`?\s*\n"
    r"(?:```[^\n]*\n)?"
    r"<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>>\s*REPLACE"
    r"(?:\r?\n```)?",
    re.DOTALL,
)
SIMPLE_BLOCK_RE = re.compile(
    r"<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)
FILE_HDR_RE = re.compile(r"(?:^|\n)(?:File:\s*|###\s+File:\s*|##\s+File:\s*|\*\*File:\*\*\s*)`?([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]+)`?")


@dataclass
class PatchBlock:
    path: str
    search: str
    replace: str


@dataclass
class PatchResult:
    ok: bool
    applied_files: List[str] = field(default_factory=list)
    diagnostics: List[str] = field(default_factory=list)
    diff_lines: int = 0
    match_tiers: List[str] = field(default_factory=list)


def strip_think_prefix(text: str) -> str:
    cleaned = THINK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        idx = cleaned.lower().rfind("</think>")
        cleaned = cleaned[idx + len("</think>") :]
    return cleaned.strip()


def _normalize_path(raw: str) -> str:
    p = raw.strip().strip("`'\"").replace("\\", "/")
    if p.startswith("File:"):
        p = p[5:].strip()
    if p.startswith("./"):
        p = p[2:]
    return p


def parse_patch_blocks(text: str, default_file: Optional[str] = None) -> List[PatchBlock]:
    body = strip_think_prefix(text).replace("\r\n", "\n").replace("\r", "\n")
    blocks: List[PatchBlock] = []
    pos = 0
    for m in SIMPLE_BLOCK_RE.finditer(body):
        prefix = body[pos : m.start()]
        path = ""
        hdrs = list(FILE_HDR_RE.finditer(prefix))
        if hdrs:
            path = _normalize_path(hdrs[-1].group(1))
        else:
            # Also check the last non-empty non-fence line right before <<<<<<< SEARCH
            tail_lines = [ln.strip() for ln in prefix.splitlines() if ln.strip() and not ln.strip().startswith("```")]
            if tail_lines:
                cand = _normalize_path(tail_lines[-1])
                if re.match(r"^[A-Za-z0-9_./-]+?\.[A-Za-z0-9]+$", cand):
                    path = cand
        if not path and default_file:
            path = _normalize_path(default_file)
        if path:
            blocks.append(PatchBlock(path=path, search=m.group(1), replace=m.group(2)))
        pos = m.end()
    return blocks


def _norm_ws_lines(lines: Sequence[str]) -> List[str]:
    return [ln.rstrip() for ln in lines]


def _dedent_lines(lines: Sequence[str]) -> List[str]:
    return [ln.strip() for ln in lines]


def _find_tier2_ws(src_lines: Sequence[str], pat_lines: Sequence[str]) -> List[int]:
    ns = _norm_ws_lines(src_lines)
    np = _norm_ws_lines(pat_lines)
    m = len(np)
    if m == 0 or m > len(ns):
        return []
    return [i for i in range(len(ns) - m + 1) if ns[i : i + m] == np]


def _find_tier3_fuzzy(src_lines: Sequence[str], pat_lines: Sequence[str]) -> Tuple[Optional[int], float, float, str]:
    m = len(pat_lines)
    if m == 0 or m > len(src_lines):
        return None, 0.0, 0.0, ""
    # Fast check: exact indentation-shifted match (all lines match after lstrip with unique hit)
    ds = _dedent_lines(src_lines)
    dp = _dedent_lines(pat_lines)
    indent_hits = [i for i in range(len(ds) - m + 1) if ds[i : i + m] == dp]
    if len(indent_hits) == 1:
        return indent_hits[0], 1.0, 0.0, "indent_shift"
    if len(indent_hits) > 1:
        return None, 1.0, 1.0, "ambiguous_indent"

    pat_joined = "\n".join(dp)
    if m < 2 and len(pat_joined) < 40:
        # Never fuzzy-match tiny single lines where one char changes semantics (+ vs *, < vs >)
        return None, 0.0, 0.0, ""
    best_idx = -1
    best_score = 0.0
    second_score = 0.0
    for i in range(len(ds) - m + 1):
        cand_joined = "\n".join(ds[i : i + m])
        score = difflib.SequenceMatcher(None, pat_joined, cand_joined).ratio()
        if score > best_score:
            second_score = best_score
            best_score = score
            best_idx = i
        elif score > second_score:
            second_score = score
    if best_idx >= 0 and best_score >= 0.88 and (best_score - second_score) >= 0.05:
        return best_idx, best_score, second_score, f"fuzzy({best_score:.3f})"
    hint = "\n".join(src_lines[best_idx : best_idx + m]) if best_idx >= 0 else ""
    return None, best_score, second_score, hint


def _reindent_replacement(src_slice: Sequence[str], pat_lines: Sequence[str], rep_lines: Sequence[str]) -> List[str]:
    def _lead_ws(lines: Sequence[str]) -> int:
        vals = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.strip()]
        return min(vals) if vals else 0

    delta = _lead_ws(src_slice) - _lead_ws(pat_lines)
    if delta == 0:
        return list(rep_lines)
    out: List[str] = []
    for ln in rep_lines:
        if not ln.strip():
            out.append("")
        elif delta > 0:
            out.append((" " * delta) + ln)
        else:
            cut = min(-delta, len(ln) - len(ln.lstrip(" ")))
            out.append(ln[cut:])
    return out


def apply_patch_blocks(repo_root: Path, blocks: Sequence[PatchBlock]) -> PatchResult:
    repo_root = Path(repo_root).resolve()
    if not blocks:
        return PatchResult(ok=False, diagnostics=["No valid SEARCH/REPLACE blocks found."])

    staged: Dict[Path, str] = {}
    eol_map: Dict[Path, str] = {}
    applied: List[str] = []
    diags: List[str] = []
    tiers: List[str] = []
    diff_lines = 0

    for idx, blk in enumerate(blocks):
        rel = _normalize_path(blk.path)
        target = (repo_root / rel).resolve()
        try:
            target.relative_to(repo_root)
        except ValueError:
            return PatchResult(ok=False, diagnostics=[f"Block {idx}: path escapes repo root: {rel}"])
        if not target.is_file():
            return PatchResult(ok=False, diagnostics=[f"Block {idx}: file not found: {rel}"])

        if target not in staged:
            raw = target.read_bytes().decode("utf-8", errors="ignore")
            eol_map[target] = "\r\n" if "\r\n" in raw else "\n"
            staged[target] = raw.replace("\r\n", "\n").replace("\r", "\n")

        content = staged[target]
        search_n = blk.search.replace("\r\n", "\n").replace("\r", "\n")
        replace_n = blk.replace.replace("\r\n", "\n").replace("\r", "\n")

        # Tier 1: exact substring match
        cnt = content.count(search_n)
        if cnt == 1:
            staged[target] = content.replace(search_n, replace_n, 1)
            tiers.append("exact")
        elif cnt > 1:
            diags.append(f"Block {idx} ({rel}): ambiguous exact match ({cnt} occurrences).")
            return PatchResult(ok=False, diagnostics=diags)
        else:
            src_lines = content.split("\n")
            pat_lines = search_n.split("\n")
            rep_lines = replace_n.split("\n")
            # Tier 2: trailing-whitespace / CRLF normalized line match
            hits2 = _find_tier2_ws(src_lines, pat_lines)
            if len(hits2) == 1:
                h = hits2[0]
                src_lines[h : h + len(pat_lines)] = rep_lines
                staged[target] = "\n".join(src_lines)
                tiers.append("ws_norm")
            elif len(hits2) > 1:
                diags.append(f"Block {idx} ({rel}): ambiguous whitespace-normalized match ({len(hits2)} occurrences).")
                return PatchResult(ok=False, diagnostics=diags)
            else:
                # Tier 3: indentation-shifted or high-similarity fuzzy match
                h3, best_s, sec_s, info = _find_tier3_fuzzy(src_lines, pat_lines)
                if h3 is None:
                    if info == "ambiguous_indent":
                        diags.append(f"Block {idx} ({rel}): ambiguous indent-shifted match.")
                    else:
                        msg = f"Block {idx} ({rel}): SEARCH block not found (best_sim={best_s:.3f}, second={sec_s:.3f})."
                        if info:
                            msg += f"\nNearest snippet:\n{info[:400]}"
                        diags.append(msg)
                    return PatchResult(ok=False, diagnostics=diags)
                adj_rep = _reindent_replacement(src_lines[h3 : h3 + len(pat_lines)], pat_lines, rep_lines)
                src_lines[h3 : h3 + len(pat_lines)] = adj_rep
                staged[target] = "\n".join(src_lines)
                tiers.append(info)

        s_ln = search_n.split("\n")
        r_ln = replace_n.split("\n")
        diff_lines += sum(
            1 for ln in difflib.unified_diff(s_ln, r_ln, lineterm="")
            if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---"))
        )
        if rel not in applied:
            applied.append(rel)

    for path, new_text in staged.items():
        eol = eol_map[path]
        final_text = new_text.replace("\n", eol) if eol == "\r\n" else new_text
        path.write_bytes(final_text.encode("utf-8"))

    return PatchResult(ok=True, applied_files=applied, diagnostics=[], diff_lines=diff_lines, match_tiers=tiers)
