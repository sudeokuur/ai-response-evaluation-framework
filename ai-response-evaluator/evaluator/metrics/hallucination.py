"""
Hallucination-detection metric.

Flags response sentences that assert specifics (numbers, proper nouns,
dates) not traceable to the supplied reference/context. This is a
precision-oriented lexical heuristic, not an entailment model -- treat the
score as a screening signal, not ground truth.

Score convention: 1.0 = no detected hallucination signals, 0.0 = heavily
unsupported. This is the inverse of a "hallucination rate".
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from evaluator.utils import split_sentences, stemmed_content_words, overlap_ratio, clamp

NUMBER_RE = re.compile(r"\b\d[\d,.]*\b")
PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b")
HEDGE_PHRASES = [
    "i think", "i believe", "it's possible", "may", "might", "could be",
    "not certain", "unclear", "i'm not sure", "as far as i know",
]


def _extract_checkable_claims(sentence: str) -> List[str]:
    """Pull out numbers and multi-word proper-noun spans as 'claims' to verify."""
    claims = list(NUMBER_RE.findall(sentence))
    claims += [pn for pn in PROPER_NOUN_RE.findall(sentence) if len(pn.split()) >= 1]
    return claims


def _is_hedged(sentence: str) -> bool:
    lowered = sentence.lower()
    return any(h in lowered for h in HEDGE_PHRASES)


def evaluate_hallucination(
    response: str,
    reference: Optional[str] = None,
) -> Dict:
    """
    Args:
        response: model output text.
        reference: supporting context/ground-truth the response should be
                   grounded in. If omitted, the metric can only flag
                   internally-suspicious patterns (e.g. oddly specific
                   unhedged numeric claims) and will note reduced confidence.

    Returns dict with score in [0, 1] (higher = less hallucination signal),
    plus the list of flagged sentences.
    """
    sentences = split_sentences(response)
    if not sentences:
        return {"score": None, "flagged_sentences": [], "notes": ["Empty response."]}

    reference_words = set(stemmed_content_words(reference)) if reference else None
    flagged = []

    for sent in sentences:
        claims = _extract_checkable_claims(sent)
        if not claims:
            continue
        if _is_hedged(sent):
            continue  # hedged claims are lower risk

        if reference_words is not None:
            sent_words = stemmed_content_words(sent)
            support = overlap_ratio(sent_words, reference_words)
            if support < 0.3:
                flagged.append({"sentence": sent, "claims": claims, "support": round(support, 3)})
        else:
            # No reference: flag unhedged sentences with multiple specific
            # claims as "worth checking" rather than confirmed hallucination.
            if len(claims) >= 2:
                flagged.append({"sentence": sent, "claims": claims, "support": None})

    checkable_sentences = [s for s in sentences if _extract_checkable_claims(s)]
    denom = max(1, len(checkable_sentences))
    score = clamp(1.0 - (len(flagged) / denom))

    notes = []
    if reference is None:
        notes.append(
            "No reference/context supplied; flags are based on unhedged, "
            "specific claims only and are a weaker signal than reference-grounded checks."
        )
    if flagged:
        notes.append(f"{len(flagged)} sentence(s) flagged as potentially unsupported.")

    return {"score": round(score, 4), "flagged_sentences": flagged, "notes": notes}
