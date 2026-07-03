"""
Minimal example of using the Evaluator programmatically (no CLI, no dataset file).

Run with:
    python examples/example_usage.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from evaluator import Evaluator, EvaluationInput
from evaluator.report import to_markdown


def main():
    evaluator = Evaluator()  # heuristic-only, no API key needed

    items = [
        EvaluationInput(
            id="example-1",
            prompt="Explain what causes rainbows, in 2-3 sentences.",
            response=(
                "Rainbows form when sunlight is refracted, dispersed, and reflected "
                "inside water droplets in the atmosphere. Because different wavelengths "
                "bend by different amounts, the light splits into the familiar band of colors. "
                "This is why rainbows appear opposite the sun, often after rain."
            ),
            reference=(
                "A rainbow is caused by light refraction, dispersion, and reflection in "
                "water droplets, resulting in a spectrum of light appearing in the sky."
            ),
            constraints=[{"type": "max_words", "value": 60}],
        ),
        EvaluationInput(
            id="example-2",
            prompt="Name the capital of France and one famous landmark there.",
            response="Paris is the capital of France.",
            required_points=["capital of France", "one famous landmark"],
        ),
    ]

    results = evaluator.evaluate_batch(items)

    for r in results:
        print(f"\n=== {r.id} ===")
        print("Overall:", r.overall_score)
        print("Dimensions:", r.dimension_scores)

    print("\n\n--- Markdown Report ---\n")
    print(to_markdown(results, title="Example Evaluation"))


if __name__ == "__main__":
    main()
