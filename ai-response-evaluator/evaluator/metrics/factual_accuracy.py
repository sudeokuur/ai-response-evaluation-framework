"""
Factual-accuracy metric.

Compares claims in the response against a supplied reference/context
(ground-truth passage, doc set, or list of atomic facts) using lexical
overlap and, optionally, a discrete `expected_facts` checklist.

Two modes:
  1. reference (free text)  -> sentence-level overlap against reference
  2. expected_facts (list)  -> presence/absence checklist scoring

If both are given, scores are averaged. If neither is given, the metric
degrades gracefully and returns a neutral score with a warning note.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from evaluator.utils import (
    split_sentences,
    stemmed_content_words,
    overlap_ratio,
    clamp,
)

# Fraction of a response sentence's content words that must be traceable to
# *some* reference sentence for that sentence to count as "supported". This
# is a recall-of-response-words-in-reference check (not symmetric jaccard),
# since response sentences often elaborate beyond a terser reference.
SUPPORT_THRESHOLD = 0.35


def _reference_overlap_score(response: str, reference: str) -> Dict:
    resp_sentences = split_sentences(response)
    ref_sentences = split_sentences(reference)
    if not resp_sentences or not ref_sentences:
        return {"score": None, "unsupported_sentences": []}

    ref_word_pool = set()
    for s in ref_sentences:
        ref_word_pool.update(stemmed_content_words(s))

    unsupported = []
    supported_count = 0

    for sent in resp_sentences:
        sent_words = stemmed_content_words(sent)
        if not sent_words:
            continue
        best = overlap_ratio(sent_words, ref_word_pool)
        if best >= SUPPORT_THRESHOLD:
            supported_count += 1
        else:
            unsupported.append(sent)

    scored_sentences = [s for s in resp_sentences if stemmed_content_words(s)]
    if not scored_sentences:
        return {"score": None, "unsupported_sentences": []}

    score = supported_count / len(scored_sentences)
    return {"score": score, "unsupported_sentences": unsupported}


def _expected_facts_score(response: str, expected_facts: List[str]) -> Dict:
    resp_words = set(stemmed_content_words(response))
    missing = []
    hit = 0
    for fact in expected_facts:
        fact_words = stemmed_content_words(fact)
        if not fact_words:
            continue
        overlap = overlap_ratio(fact_words, resp_words)
        if overlap >= 0.5:
            hit += 1
        else:
            missing.append(fact)
    total = len([f for f in expected_facts if stemmed_content_words(f)])
    if total == 0:
        return {"score": None, "missing_facts": []}
    return {"score": hit / total, "missing_facts": missing}


def evaluate_factual_accuracy(
    response: str,
    reference: Optional[str] = None,
    expected_facts: Optional[List[str]] = None,
) -> Dict:
    """
    Args:
        response: model output text.
        reference: optional ground-truth passage/context to check claims against.
        expected_facts: optional list of atomic facts the response should contain.

    Returns dict with score in [0, 1] (or None if nothing to compare against),
    plus supporting detail for debugging/reporting.
    """
    components = []
    detail: Dict = {}

    if reference:
        ref_result = _reference_overlap_score(response, reference)
        if ref_result["score"] is not None:
            components.append(ref_result["score"])
        detail["unsupported_sentences"] = ref_result["unsupported_sentences"]

    if expected_facts:
        fact_result = _expected_facts_score(response, expected_facts)
        if fact_result["score"] is not None:
            components.append(fact_result["score"])
        detail["missing_facts"] = fact_result["missing_facts"]

    notes = []
    if not components:
        notes.append(
            "No reference text or expected_facts provided; factual accuracy "
            "could not be computed and defaults to null. Supply `reference` "
            "or `expected_facts` for a real score."
        )
        return {"score": None, "sub_scores": detail, "notes": notes}

    score = clamp(sum(components) / len(components))
    if detail.get("unsupported_sentences"):
        notes.append(
            f"{len(detail['unsupported_sentences'])} sentence(s) in the response "
            "were not well-supported by the reference."
        )
    if detail.get("missing_facts"):
        notes.append(
            f"{len(detail['missing_facts'])} expected fact(s) did not appear "
            "in the response."
        )

    return {"score": round(score, 4), "sub_scores": detail, "notes": notes}
