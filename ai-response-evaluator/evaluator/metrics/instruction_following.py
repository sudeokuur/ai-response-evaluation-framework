"""
Instruction-following metric.

Extracts checkable constraints from the prompt (format, length, keyword
inclusion, list/code-block requirements, explicit "must/should" clauses)
and checks whether the response satisfies them.

Also accepts an explicit `constraints` list to bypass extraction, e.g.:

    constraints = [
        {"type": "max_words", "value": 150},
        {"type": "must_include", "value": "disclaimer"},
        {"type": "format", "value": "bullet_list"},
    ]
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from evaluator.utils import word_count, clamp

FORMAT_CHECKS = {
    "bullet_list": lambda text: bool(re.search(r"(^|\n)\s*[-*•]\s+", text)),
    "numbered_list": lambda text: bool(re.search(r"(^|\n)\s*\d+[.)]\s+", text)),
    "code_block": lambda text: "```" in text,
    "json": lambda text: _looks_like_json(text),
    "table": lambda text: "|" in text and bool(re.search(r"\n\s*\|?[-:]+\|", text)),
}

PROMPT_CONSTRAINT_PATTERNS = [
    (re.compile(r"in (?:at least|no more than|under|fewer than)?\s*(\d+)\s+words?", re.I),
     "max_words"),
    (re.compile(r"at least\s+(\d+)\s+words?", re.I), "min_words"),
    (re.compile(r"use (?:a |an )?bullet(?:ed)? (?:point|list)", re.I), "format:bullet_list"),
    (re.compile(r"numbered list", re.I), "format:numbered_list"),
    (re.compile(r"as (?:a |an )?json", re.I), "format:json"),
    (re.compile(r"code block|in code", re.I), "format:code_block"),
    (re.compile(r"as a table", re.I), "format:table"),
]


def _looks_like_json(text: str) -> bool:
    stripped = text.strip()
    return (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    )


def extract_constraints_from_prompt(prompt: str) -> List[Dict]:
    """Best-effort extraction of checkable constraints from a natural-language prompt."""
    constraints: List[Dict] = []
    if not prompt:
        return constraints

    for pattern, ctype in PROMPT_CONSTRAINT_PATTERNS:
        m = pattern.search(prompt)
        if not m:
            continue
        if ctype in ("max_words", "min_words"):
            constraints.append({"type": ctype, "value": int(m.group(1))})
        elif ctype.startswith("format:"):
            constraints.append({"type": "format", "value": ctype.split(":", 1)[1]})

    # explicit "must/should include X" clauses
    for m in re.finditer(r"(?:must|should) (?:include|mention|contain) ([^.,;\n]+)", prompt, re.I):
        constraints.append({"type": "must_include", "value": m.group(1).strip()})

    return constraints


def _check_constraint(constraint: Dict, response: str) -> Dict:
    ctype = constraint["type"]
    value = constraint["value"]

    if ctype == "max_words":
        wc = word_count(response)
        passed = wc <= value
        return {"type": ctype, "value": value, "passed": passed,
                "detail": f"response has {wc} words"}

    if ctype == "min_words":
        wc = word_count(response)
        passed = wc >= value
        return {"type": ctype, "value": value, "passed": passed,
                "detail": f"response has {wc} words"}

    if ctype == "format":
        check_fn = FORMAT_CHECKS.get(value)
        passed = bool(check_fn(response)) if check_fn else False
        return {"type": ctype, "value": value, "passed": passed,
                "detail": f"format '{value}' " + ("found" if passed else "not found")}

    if ctype == "must_include":
        passed = value.lower() in response.lower()
        return {"type": ctype, "value": value, "passed": passed,
                "detail": f"phrase '{value}' " + ("found" if passed else "missing")}

    return {"type": ctype, "value": value, "passed": False, "detail": "unknown constraint type"}


def evaluate_instruction_following(
    response: str,
    prompt: Optional[str] = None,
    constraints: Optional[List[Dict]] = None,
) -> Dict:
    """
    Args:
        response: model output text.
        prompt: original instruction/prompt (used for auto-extraction if
                `constraints` isn't supplied).
        constraints: optional explicit list of constraint dicts, see module
                docstring for schema. Takes precedence over auto-extraction.

    Returns dict with score in [0, 1] (or None if no constraints found),
    plus a per-constraint checklist.
    """
    resolved = constraints if constraints is not None else extract_constraints_from_prompt(prompt or "")

    if not resolved:
        return {
            "score": None,
            "checklist": [],
            "notes": ["No checkable constraints found in prompt; supply `constraints` "
                      "explicitly for a real score."],
        }

    checklist = [_check_constraint(c, response) for c in resolved]
    passed = sum(1 for c in checklist if c["passed"])
    score = clamp(passed / len(checklist))

    notes = []
    failed = [c for c in checklist if not c["passed"]]
    if failed:
        notes.append(f"{len(failed)}/{len(checklist)} constraint(s) not satisfied.")

    return {"score": round(score, 4), "checklist": checklist, "notes": notes}
