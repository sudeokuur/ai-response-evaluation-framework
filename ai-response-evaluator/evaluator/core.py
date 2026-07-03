"""
Core aggregation engine: EvaluationInput, EvaluationResult, and Evaluator.

The Evaluator runs each of the five metric modules over a single
(prompt, response) pair, optionally blends in an LLM judge score, and
produces a weighted overall score plus a structured breakdown suitable
for JSON/Markdown reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from evaluator.metrics import (
    evaluate_reasoning,
    evaluate_factual_accuracy,
    evaluate_instruction_following,
    evaluate_hallucination,
    evaluate_completeness,
)
from evaluator.llm_judge import LLMJudge

DEFAULT_WEIGHTS: Dict[str, float] = {
    "reasoning": 0.20,
    "factual_accuracy": 0.25,
    "instruction_following": 0.20,
    "hallucination": 0.20,
    "completeness": 0.15,
}


@dataclass
class EvaluationInput:
    """A single item to evaluate."""
    prompt: str
    response: str
    reference: Optional[str] = None
    expected_facts: Optional[List[str]] = None
    constraints: Optional[List[Dict]] = None
    required_points: Optional[List[str]] = None
    id: Optional[str] = None


@dataclass
class EvaluationResult:
    id: Optional[str]
    overall_score: Optional[float]
    dimension_scores: Dict[str, Optional[float]]
    details: Dict[str, Dict] = field(default_factory=dict)
    weights_used: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "overall_score": self.overall_score,
            "dimension_scores": self.dimension_scores,
            "details": self.details,
            "weights_used": self.weights_used,
        }


class Evaluator:
    """
    Runs the five standardized metrics over one or more responses.

    Example:
        evaluator = Evaluator()
        result = evaluator.evaluate(EvaluationInput(
            prompt="Explain why the sky is blue in under 50 words.",
            response="The sky is blue because of Rayleigh scattering...",
        ))
        print(result.overall_score, result.dimension_scores)
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        use_llm_judge: bool = False,
        llm_judge: Optional[LLMJudge] = None,
        llm_blend_ratio: float = 0.5,
    ):
        self.weights = weights or dict(DEFAULT_WEIGHTS)
        self._validate_weights(self.weights)
        self.use_llm_judge = use_llm_judge
        self.llm_judge = llm_judge or (LLMJudge() if use_llm_judge else None)
        self.llm_blend_ratio = llm_blend_ratio

    @staticmethod
    def _validate_weights(weights: Dict[str, float]) -> None:
        missing = set(DEFAULT_WEIGHTS) - set(weights)
        if missing:
            raise ValueError(f"weights missing required dimensions: {missing}")
        total = sum(weights.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"weights must sum to 1.0 (got {total})")

    def _maybe_blend_llm(self, dimension: str, heuristic_score: Optional[float],
                          item: EvaluationInput) -> Optional[float]:
        if not self.use_llm_judge or self.llm_judge is None or not self.llm_judge.available:
            return heuristic_score

        judged = self.llm_judge.judge_dimension(
            dimension=dimension,
            prompt=item.prompt,
            response=item.response,
            reference=item.reference,
        )
        llm_score = judged.get("score")
        if llm_score is None:
            return heuristic_score
        if heuristic_score is None:
            return llm_score
        r = self.llm_blend_ratio
        return round((1 - r) * heuristic_score + r * llm_score, 4)

    def evaluate(self, item: EvaluationInput) -> EvaluationResult:
        details: Dict[str, Dict] = {}

        details["reasoning"] = evaluate_reasoning(item.response, prompt=item.prompt)
        details["factual_accuracy"] = evaluate_factual_accuracy(
            item.response, reference=item.reference, expected_facts=item.expected_facts
        )
        details["instruction_following"] = evaluate_instruction_following(
            item.response, prompt=item.prompt, constraints=item.constraints
        )
        details["hallucination"] = evaluate_hallucination(item.response, reference=item.reference)
        details["completeness"] = evaluate_completeness(
            item.response, prompt=item.prompt, required_points=item.required_points
        )

        dimension_scores: Dict[str, Optional[float]] = {}
        for dim, result in details.items():
            dimension_scores[dim] = self._maybe_blend_llm(dim, result.get("score"), item)

        scored = {d: s for d, s in dimension_scores.items() if s is not None}
        if scored:
            weight_sum = sum(self.weights[d] for d in scored)
            overall = sum(self.weights[d] * s for d, s in scored.items()) / weight_sum
            overall = round(overall, 4)
        else:
            overall = None

        return EvaluationResult(
            id=item.id,
            overall_score=overall,
            dimension_scores=dimension_scores,
            details=details,
            weights_used=self.weights,
        )

    def evaluate_batch(self, items: List[EvaluationInput]) -> List[EvaluationResult]:
        return [self.evaluate(item) for item in items]
