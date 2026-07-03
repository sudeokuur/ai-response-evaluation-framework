"""
Completeness metric.

Estimates whether the response addresses every discrete requirement in the
prompt. Requirements are extracted from:
  - explicit sub-questions (question marks, "and", enumerated asks)
  - an optional explicit `required_points` checklist (recommended for
    reliable scoring)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from evaluator.utils import stemmed_content_words, overlap_ratio, clamp

QUESTION_SPLIT_RE = re.compile(r"[^.!?]*\?")
ENUMERATION_RE = re.compile(r"\b\d+[.)]\s+[^\n]+")

MATCH_THRESHOLD = 0.4


def extract_required_points(prompt: str) -> List[str]:
    if not prompt:
        return []
    points: List[str] = []

    points += [q.strip() for q in QUESTION_SPLIT_RE.findall(prompt) if q.strip()]
    points += [e.strip() for e in ENUMERATION_RE.findall(prompt)]

    # Fallback: split on " and " for compound asks like "explain X and compare it to Y".
    # Only apply when there's an actual conjunction producing 2+ substantive
    # clauses -- a single plain instruction ("Tell me something.") isn't a
    # multi-part requirement and shouldn't be scored as incomplete.
    if not points and re.search(r"\band\b", prompt, re.IGNORECASE):
        clauses = [c.strip(" .") for c in re.split(r"\band\b", prompt, flags=re.IGNORECASE)]
        clauses = [c for c in clauses if len(c.split()) >= 3]
        if len(clauses) >= 2:
            points.extend(clauses)

    # De-duplicate while preserving order
    seen = set()
    deduped = []
    for p in points:
        key = p.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return deduped


def evaluate_completeness(
    response: str,
    prompt: Optional[str] = None,
    required_points: Optional[List[str]] = None,
) -> Dict:
    """
    Args:
        response: model output text.
        prompt: original instruction (used for auto-extraction of required
                points if `required_points` isn't supplied).
        required_points: optional explicit list of things the response must
                address. Strongly recommended for reliable scoring.

    Returns dict with score in [0, 1] (or None if no requirements found),
    plus a per-point checklist.
    """
    points = required_points if required_points is not None else extract_required_points(prompt or "")

    if not points:
        return {
            "score": None,
            "checklist": [],
            "notes": ["No discrete requirements found in prompt; supply "
                      "`required_points` explicitly for a real score."],
        }

    resp_words = set(stemmed_content_words(response))
    checklist = []
    addressed = 0
    for point in points:
        point_words = stemmed_content_words(point)
        if not point_words:
            continue
        sim = overlap_ratio(point_words, resp_words)
        is_addressed = sim >= MATCH_THRESHOLD
        if is_addressed:
            addressed += 1
        checklist.append({"point": point, "addressed": is_addressed, "overlap": round(sim, 3)})

    if not checklist:
        return {"score": None, "checklist": [], "notes": ["Requirements extracted but empty after filtering."]}

    score = clamp(addressed / len(checklist))
    notes = []
    missed = [c["point"] for c in checklist if not c["addressed"]]
    if missed:
        notes.append(f"{len(missed)}/{len(checklist)} requirement(s) appear unaddressed.")

    return {"score": round(score, 4), "checklist": checklist, "notes": notes}
