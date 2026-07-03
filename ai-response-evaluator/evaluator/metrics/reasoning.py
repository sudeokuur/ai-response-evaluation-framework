"""
Reasoning-quality metric.

Heuristically scores a response on:
  - presence of explicit reasoning structure (steps, connectives)
  - internal consistency (no direct self-contradiction cues)
  - logical connective density (therefore, because, since, thus...)
  - length-appropriateness of the reasoning chain

This is a rule-based approximation. For higher-fidelity scoring, plug an
LLM judge in via evaluator.llm_judge.LLMJudge and blend the scores.
"""

from __future__ import annotations

import re
from typing import Dict, List

from evaluator.utils import split_sentences, tokenize, clamp

STEP_MARKERS = re.compile(
    r"^\s*(step\s*\d+|[0-9]+[.)]|first(ly)?|second(ly)?|third(ly)?|next|"
    r"then|finally|lastly)\b",
    re.IGNORECASE,
)

CONNECTIVES = [
    "because", "therefore", "thus", "hence", "since", "so that", "as a result",
    "consequently", "this means", "which implies", "given that", "due to",
]

CONTRADICTION_PAIRS = [
    ("always", "never"), ("all", "none"), ("is not", "is"),
    ("cannot", "can"), ("true", "false"), ("increase", "decrease"),
]


def _structure_score(sentences: List[str]) -> float:
    if not sentences:
        return 0.0
    marked = sum(1 for s in sentences if STEP_MARKERS.match(s))
    # A response doesn't need every sentence marked; reward any clear structure.
    if marked == 0:
        return 0.0
    return clamp(marked / max(3, len(sentences) // 2))


def _connective_score(text: str) -> float:
    lowered = text.lower()
    hits = sum(1 for c in CONNECTIVES if c in lowered)
    return clamp(hits / 4.0)


def _contradiction_penalty(sentences: List[str]) -> float:
    """Very coarse self-contradiction detector between sentence pairs."""
    joined = [s.lower() for s in sentences]
    penalty = 0.0
    for i in range(len(joined)):
        for a, b in CONTRADICTION_PAIRS:
            if a in joined[i]:
                for j in range(len(joined)):
                    if i != j and b in joined[j]:
                        # crude proximity/topic overlap check to reduce false positives
                        shared = set(tokenize(joined[i])) & set(tokenize(joined[j]))
                        if len(shared) >= 3:
                            penalty += 0.15
    return clamp(penalty, 0.0, 0.6)


def _length_appropriateness(sentences: List[str], prompt: str | None) -> float:
    n = len(sentences)
    if n == 0:
        return 0.0
    # Reasoning-heavy prompts warrant multi-sentence chains; penalize one-liners
    # for prompts that look like they need explanation.
    needs_reasoning = bool(
        prompt and re.search(r"\b(why|how|explain|reason|solve|prove|analy[sz]e)\b",
                              prompt, re.IGNORECASE)
    )
    if needs_reasoning:
        if n == 1:
            return 0.2
        if n < 3:
            return 0.55
        return 1.0
    return 1.0 if n >= 1 else 0.0


def evaluate_reasoning(response: str, prompt: str | None = None) -> Dict:
    """
    Returns a dict:
        {
            "score": float in [0, 1],
            "sub_scores": {...},
            "notes": [str, ...],
        }
    """
    sentences = split_sentences(response)
    structure = _structure_score(sentences)
    connectives = _connective_score(response)
    length_fit = _length_appropriateness(sentences, prompt)
    contradiction_penalty = _contradiction_penalty(sentences)

    raw = 0.35 * structure + 0.35 * connectives + 0.30 * length_fit
    score = clamp(raw - contradiction_penalty)

    notes = []
    if structure == 0.0:
        notes.append("No explicit step-by-step or ordered structure detected.")
    if connectives < 0.25:
        notes.append("Few logical connectives (because/therefore/etc.) found.")
    if contradiction_penalty > 0:
        notes.append("Potential internal contradiction detected between sentences.")
    if length_fit < 0.5:
        notes.append("Response may be too short given the reasoning demanded by the prompt.")

    return {
        "score": round(score, 4),
        "sub_scores": {
            "structure": round(structure, 4),
            "connective_density": round(connectives, 4),
            "length_appropriateness": round(length_fit, 4),
            "contradiction_penalty": round(contradiction_penalty, 4),
        },
        "notes": notes,
    }
