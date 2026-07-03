#!/usr/bin/env python3
"""
CLI for running the evaluation framework over a JSON dataset.

Dataset format (list of objects):
[
  {
    "id": "item-1",
    "prompt": "Explain why the sky is blue in under 50 words.",
    "response": "The sky is blue because of Rayleigh scattering ...",
    "reference": "optional ground-truth passage",
    "expected_facts": ["optional", "list", "of facts"],
    "constraints": [{"type": "max_words", "value": 50}],
    "required_points": ["optional explicit checklist"]
  }
]

Usage:
    python evaluate.py --input data/sample_eval_dataset.json \\
        --json-out results.json --md-out results.md

    python evaluate.py --input data/sample_eval_dataset.json --use-llm-judge
"""

from __future__ import annotations

import argparse
import json
import sys

from evaluator.core import Evaluator, EvaluationInput
from evaluator.report import to_markdown, to_json, save_report, summarize


def load_dataset(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Dataset must be a JSON list of evaluation items.")
    return [EvaluationInput(**item) for item in data]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate AI-generated responses.")
    parser.add_argument("--input", required=True, help="Path to JSON dataset.")
    parser.add_argument("--json-out", default=None, help="Where to write JSON results.")
    parser.add_argument("--md-out", default=None, help="Where to write Markdown report.")
    parser.add_argument("--use-llm-judge", action="store_true",
                         help="Blend in an LLM judge score (requires ANTHROPIC_API_KEY).")
    parser.add_argument("--llm-blend-ratio", type=float, default=0.5,
                         help="Weight given to the LLM judge vs heuristic score (0-1).")
    parser.add_argument("--quiet", action="store_true", help="Suppress stdout summary.")
    args = parser.parse_args()

    items = load_dataset(args.input)
    evaluator = Evaluator(use_llm_judge=args.use_llm_judge, llm_blend_ratio=args.llm_blend_ratio)
    results = evaluator.evaluate_batch(items)

    if args.json_out or args.md_out:
        save_report(results, json_path=args.json_out, markdown_path=args.md_out)

    if not args.quiet:
        print(json.dumps(summarize(results), indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
