"""
Optional LLM-as-judge backend.

The rule-based metrics in evaluator/metrics/* work with zero dependencies
and no API key. If you want higher-fidelity scoring, this module wraps the
Anthropic API to have a model judge a response directly and blends that
score with the heuristic one.

Usage:
    from evaluator.llm_judge import LLMJudge

    judge = LLMJudge()  # reads ANTHROPIC_API_KEY from env
    result = judge.judge_dimension(
        dimension="reasoning",
        prompt=prompt,
        response=response,
        reference=reference,
    )
    # result -> {"score": 0.0-1.0, "explanation": "..."}

If the `anthropic` package or API key isn't available, `LLMJudge.available`
is False and callers should fall back to heuristic-only scoring.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, Optional

try:
    import anthropic  # type: ignore
    _HAS_SDK = True
except ImportError:
    _HAS_SDK = False

DIMENSION_RUBRICS = {
    "reasoning": (
        "Judge the logical soundness and clarity of the reasoning in the RESPONSE. "
        "Consider whether steps follow from each other, whether conclusions are "
        "supported, and whether the reasoning is free of contradictions."
    ),
    "factual_accuracy": (
        "Judge whether factual claims in the RESPONSE are accurate, using the "
        "REFERENCE as ground truth if provided, otherwise your own knowledge. "
        "Penalize incorrect or unverifiable factual claims."
    ),
    "instruction_following": (
        "Judge how well the RESPONSE follows every explicit and implicit "
        "instruction in the PROMPT (format, length, tone, required content)."
    ),
    "hallucination": (
        "Judge whether the RESPONSE contains fabricated details -- facts, "
        "citations, quotes, or specifics -- not supported by the REFERENCE "
        "(or plausible general knowledge if no reference is given). "
        "Score 1.0 for no fabrication, 0.0 for heavy fabrication."
    ),
    "completeness": (
        "Judge whether the RESPONSE fully addresses every part of the PROMPT, "
        "with nothing significant left unanswered."
    ),
}

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMJudge:
    def __init__(self, model: str = "claude-sonnet-4-6", api_key: Optional[str] = None):
        self.model = model
        self.available = _HAS_SDK and bool(api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self._client = None
        if self.available:
            self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def judge_dimension(
        self,
        dimension: str,
        prompt: str,
        response: str,
        reference: Optional[str] = None,
    ) -> Dict:
        if not self.available:
            return {"score": None, "explanation": "LLMJudge unavailable (no SDK/API key)."}

        rubric = DIMENSION_RUBRICS.get(dimension, "Judge the overall quality of the RESPONSE.")
        user_msg = (
            f"{rubric}\n\n"
            f"PROMPT:\n{prompt}\n\n"
            f"RESPONSE:\n{response}\n\n"
            + (f"REFERENCE:\n{reference}\n\n" if reference else "")
            + "Return ONLY a JSON object: "
              '{"score": <float 0.0-1.0>, "explanation": "<one sentence>"}'
        )

        try:
            message = self._client.messages.create(
                model=self.model,
                max_tokens=300,
                messages=[{"role": "user", "content": user_msg}],
            )
            text = "".join(
                block.text for block in message.content if getattr(block, "type", None) == "text"
            )
            match = _JSON_BLOCK_RE.search(text)
            if not match:
                return {"score": None, "explanation": f"Could not parse judge output: {text[:200]}"}
            parsed = json.loads(match.group(0))
            score = float(parsed.get("score"))
            score = max(0.0, min(1.0, score))
            return {"score": round(score, 4), "explanation": parsed.get("explanation", "")}
        except Exception as exc:  # pragma: no cover - network/SDK errors
            return {"score": None, "explanation": f"LLM judge call failed: {exc}"}
