"""Deterministic IFEval instruction verifiers (all 25 standard IDs)."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

_ABBREV_RE = re.compile(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", re.IGNORECASE)


def _split_words(text: str) -> List[str]:
    return re.findall(r"\b[\w']+\b", text)


def _split_sentences(text: str) -> List[str]:
    t = text.strip()
    if not t:
        return []
    # Protect common abbreviations before splitting
    safe = _ABBREV_RE.sub(lambda m: m.group(0)[:-1] + "<DOT>", t)
    parts = re.split(r"[.!?]+(?:\s+|$)", safe)
    return [p.replace("<DOT>", ".").strip() for p in parts if p.strip()]


def _split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def _check_relation(count: int, target: int, relation: str) -> bool:
    rel = (relation or "").strip().lower()
    if rel == "at least":
        return count >= target
    if rel == "less than":
        return count < target
    if rel in ("at most", "no more than"):
        return count <= target
    if rel in ("more than", "greater than"):
        return count > target
    return count == target


def _strip_json_fences(text: str) -> str:
    t = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", t, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m2 = re.fullmatch(r"```(?:json)?(.*?)```", t, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return t


def _count_english_capital_words(text: str) -> int:
    cnt = 0
    for w in _split_words(text):
        letters = [c for c in w if c.isalpha()]
        if letters and all(c.isupper() for c in letters):
            cnt += 1
    return cnt


def verify_ifeval_instruction(response: str, instruction_id: str, kwargs: Dict[str, Any]) -> bool:
    """Verify one Google IFEval constraint deterministically."""
    kw = kwargs or {}
    r = response or ""
    r_strip = r.strip()
    iid = instruction_id.strip()

    if iid == "keywords:existence":
        kws = kw.get("keywords") or []
        rl = r.lower()
        return all(str(k).lower() in rl for k in kws)

    if iid == "keywords:frequency":
        word = str(kw.get("keyword") or "")
        if not word:
            return False
        cnt = len(re.findall(rf"\b{re.escape(word)}\b", r, flags=re.IGNORECASE))
        return _check_relation(cnt, int(kw.get("frequency") or 0), str(kw.get("relation") or "at least"))

    if iid == "keywords:forbidden_words":
        forb = kw.get("forbidden_words") or []
        rl = r.lower()
        return all(not re.search(rf"\b{re.escape(str(w).lower())}\b", rl) for w in forb if str(w).strip())

    if iid == "keywords:letter_frequency":
        letter = str(kw.get("letter") or "")
        if not letter:
            return False
        cnt = r.lower().count(letter.lower())
        return _check_relation(cnt, int(kw.get("let_frequency") or 0), str(kw.get("let_relation") or "at least"))

    if iid == "language:response_language":
        lang = str(kw.get("language") or "en").lower()
        if lang == "en":
            ascii_letters = sum(1 for c in r if "a" <= c.lower() <= "z")
            all_letters = sum(1 for c in r if c.isalpha())
            return all_letters > 0 and (ascii_letters / all_letters) >= 0.85
        # Non-Latin script smoke checks for common IFEval languages
        if lang in ("zh", "zh-cn", "zh-tw"):
            return any("\u4e00" <= c <= "\u9fff" for c in r)
        if lang == "ja":
            return any("\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff" for c in r)
        if lang == "ko":
            return any("\uac00" <= c <= "\ud7af" for c in r)
        if lang in ("ru", "uk", "bg"):
            return any("\u0400" <= c <= "\u04ff" for c in r)
        if lang == "ar":
            return any("\u0600" <= c <= "\u06ff" for c in r)
        if lang == "hi":
            return any("\u0900" <= c <= "\u097f" for c in r)
        if lang == "he":
            return any("\u0590" <= c <= "\u05ff" for c in r)
        if lang == "th":
            return any("\u0e00" <= c <= "\u0e7f" for c in r)
        if lang == "el":
            return any("\u0370" <= c <= "\u03ff" for c in r)
        # Other Latin-script languages: require non-empty response
        return bool(r_strip)

    if iid == "length_constraints:number_sentences":
        n = len(_split_sentences(r))
        return _check_relation(n, int(kw.get("num_sentences") or 0), str(kw.get("relation") or "at least"))

    if iid == "length_constraints:number_paragraphs":
        target = int(kw.get("num_paragraphs") or 0)
        paras = [p.strip() for p in r.split("***") if p.strip()] if "***" in r else _split_paragraphs(r)
        return len(paras) == target

    if iid == "length_constraints:number_words":
        n = len(_split_words(r))
        return _check_relation(n, int(kw.get("num_words") or 0), str(kw.get("relation") or "at least"))

    if iid == "length_constraints:nth_paragraph_first_word":
        n_paras = int(kw.get("num_paragraphs") or 0)
        nth = int(kw.get("nth_paragraph") or 1)
        first_word = str(kw.get("first_word") or "").strip().lower()
        paras = _split_paragraphs(r)
        if len(paras) != n_paras or nth < 1 or nth > len(paras):
            return False
        ws = _split_words(paras[nth - 1])
        return bool(ws) and ws[0].lower() == first_word

    if iid == "detectable_content:number_placeholders":
        target = int(kw.get("num_placeholders") or 1)
        found = re.findall(r"\[[^\]]+\]", r)
        return len(found) >= target

    if iid == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker") or "P.S.").strip()
        pat = re.escape(marker)
        if marker.lower().replace(".", "") == "ps":
            return bool(re.search(r"(?i)\bP\.?\s*S\.?\s*[:\-]?\s*\S", r))
        if marker.lower().replace(".", "") == "pps":
            return bool(re.search(r"(?i)\bP\.?\s*P\.?\s*S\.?\s*[:\-]?\s*\S", r))
        return bool(re.search(pat, r, flags=re.IGNORECASE))

    if iid == "detectable_format:number_bullet_lists":
        target = int(kw.get("num_bullets") or 1)
        bullets = re.findall(r"^\s*(?:[\*\-\u2022])\s+\S+", r, flags=re.MULTILINE)
        return len(bullets) == target

    if iid == "detectable_format:constrained_response":
        opts = (
            "My answer is yes.",
            "My answer is no.",
            "My answer is maybe.",
        )
        return any(o.lower() in r.lower() for o in opts)

    if iid == "detectable_format:number_highlighted_sections":
        target = int(kw.get("num_highlights") or 1)
        found = re.findall(r"\*[^*\n]+\*", r)
        return len(found) >= target

    if iid == "detectable_format:multiple_sections":
        spliter = str(kw.get("section_spliter") or "SECTION").strip()
        target = int(kw.get("num_sections") or 1)
        found = re.findall(rf"{re.escape(spliter)}\s*\d+", r, flags=re.IGNORECASE)
        return len(found) >= target

    if iid == "detectable_format:json_format":
        cand = _strip_json_fences(r)
        if not cand:
            return False
        try:
            obj = json.loads(cand)
            return isinstance(obj, (dict, list))
        except Exception:
            return False

    if iid == "detectable_format:title":
        return bool(re.search(r"<<[^<>\n]+>>", r))

    if iid == "combination:two_responses":
        parts = [p.strip() for p in r.split("******")]
        return len(parts) == 2 and bool(parts[0]) and bool(parts[1]) and parts[0] != parts[1]

    if iid == "combination:repeat_prompt":
        p = str(kw.get("prompt_to_repeat") or "").strip()
        return bool(p) and r_strip.lower().startswith(p.lower()) and len(r_strip) > len(p)

    if iid == "startend:end_checker":
        ep = str(kw.get("end_phrase") or "").strip()
        return bool(ep) and r_strip.lower().rstrip("\"'").endswith(ep.lower().rstrip("\"'"))

    if iid == "change_case:capital_word_frequency":
        cnt = _count_english_capital_words(r)
        return _check_relation(cnt, int(kw.get("capital_frequency") or 0), str(kw.get("capital_relation") or "at least"))

    if iid == "change_case:english_capital":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.isupper() for c in letters)

    if iid == "change_case:english_lowercase":
        letters = [c for c in r if c.isalpha()]
        return bool(letters) and all(c.islower() for c in letters)

    if iid == "punctuation:no_comma":
        return "," not in r

    if iid == "startend:quotation":
        return len(r_strip) >= 2 and r_strip[0] == '"' and r_strip[-1] == '"'

    return False


def verify_ifeval_prompt(
    response: str,
    instruction_ids: Sequence[str],
    kwargs_list: Sequence[Optional[Dict[str, Any]]],
) -> Tuple[bool, List[bool], Dict[str, Any]]:
    """Returns (prompt_strict_pass, per_instruction_flags, detail)."""
    checks: List[bool] = []
    for i, iid in enumerate(instruction_ids):
        kw = (kwargs_list[i] if i < len(kwargs_list) and kwargs_list[i] else {})
        checks.append(bool(verify_ifeval_instruction(response, iid, kw)))
    ok_all = bool(checks) and all(checks)
    return ok_all, checks, {
        "n_instructions": len(checks),
        "n_passed": sum(1 for c in checks if c),
    }


