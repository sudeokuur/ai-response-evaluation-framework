"""Shared text-processing helpers used across metric modules."""

from __future__ import annotations

import re
from typing import Iterable, List, Set

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "of", "to",
    "in", "on", "at", "for", "with", "by", "from", "as", "is", "are", "was",
    "were", "be", "been", "being", "this", "that", "these", "those", "it",
    "its", "i", "you", "he", "she", "we", "they", "them", "his", "her",
    "their", "our", "your", "not", "no", "do", "does", "did", "will",
    "would", "can", "could", "should", "shall", "may", "might", "must",
    "about", "into", "than", "which", "what", "who", "whom", "there",
}


def tokenize(text: str) -> List[str]:
    """Lowercase word tokenizer (alphanumeric + apostrophes)."""
    return [w.lower() for w in _WORD_RE.findall(text or "")]


def content_words(text: str) -> List[str]:
    """Tokens with stopwords removed, useful for overlap-style metrics."""
    return [w for w in tokenize(text) if w not in STOPWORDS and len(w) > 1]


_SUFFIXES = ("ations", "ation", "ising", "izing", "ised", "ized", "ies",
             "ion", "ing", "edly", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    """
    Very lightweight suffix-stripping stemmer (not Porter-complete). Good
    enough to match e.g. 'reflect'/'reflected'/'reflection' for lexical
    overlap metrics without pulling in an NLP dependency.
    """
    w = word.lower()
    if len(w) <= 4:
        return w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def stemmed_content_words(text: str) -> List[str]:
    """content_words() passed through the lightweight stemmer."""
    return [stem(w) for w in content_words(text)]


def split_sentences(text: str) -> List[str]:
    """Naive but dependency-free sentence splitter."""
    text = (text or "").strip()
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def ngrams(tokens: List[str], n: int) -> List[str]:
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def jaccard_similarity(a: Iterable[str], b: Iterable[str]) -> float:
    set_a, set_b = set(a), set(b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def overlap_ratio(candidate: Iterable[str], reference: Iterable[str]) -> float:
    """Fraction of candidate tokens that also appear in reference."""
    cand = list(candidate)
    if not cand:
        return 0.0
    ref_set = set(reference)
    hits = sum(1 for tok in cand if tok in ref_set)
    return hits / len(cand)


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def word_count(text: str) -> int:
    return len(tokenize(text))
