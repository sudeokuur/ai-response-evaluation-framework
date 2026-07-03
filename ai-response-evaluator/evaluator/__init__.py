"""
ai-response-evaluator
======================

A lightweight, dependency-light framework for evaluating AI-generated
responses across five standardized dimensions:

    - Reasoning quality
    - Factual accuracy
    - Instruction following
    - Hallucination detection
    - Completeness

See README.md for usage examples.
"""

from evaluator.core import Evaluator, EvaluationResult, EvaluationInput

__version__ = "0.1.0"
__all__ = ["Evaluator", "EvaluationResult", "EvaluationInput"]
