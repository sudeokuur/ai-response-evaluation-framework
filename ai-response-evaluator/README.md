# AI Response Evaluator

A Python framework for evaluating AI-generated responses across five standardized
dimensions: **reasoning**, **factual accuracy**, **instruction following**,
**hallucination detection**, and **completeness**.

The core metrics are dependency-free, rule-based heuristics that run entirely
offline — no API key required. An optional LLM-as-judge backend can be blended
in for higher-fidelity scoring when you have an Anthropic API key available.

## Features

- **Five standardized metrics**, each independently usable or combined into a weighted overall score
- **Zero required dependencies** — pure Python standard library
- **Optional LLM-as-judge blending** for nuanced, model-graded scoring
- **Batch evaluation** over JSON datasets via CLI
- **JSON and Markdown report generation**
- **Configurable metric weights** to match your evaluation priorities
- **Fully tested** with pytest

## Installation

```bash
git clone https://github.com/yourusername/ai-response-evaluator.git
cd ai-response-evaluator
pip install -r requirements.txt

# optional: enable LLM-as-judge blending
pip install anthropic
```

No install step is strictly required — the `evaluator/` package works directly
from a checkout as long as it's on your `PYTHONPATH`.

## Quick Start

```python
from evaluator import Evaluator, EvaluationInput

evaluator = Evaluator()

result = evaluator.evaluate(EvaluationInput(
    prompt="Explain why the sky is blue in under 50 words.",
    response="The sky is blue because of Rayleigh scattering of sunlight off air molecules.",
    reference="The sky is blue due to Rayleigh scattering of sunlight in the atmosphere.",
    constraints=[{"type": "max_words", "value": 50}],
))

print(result.overall_score)      # 0.87
print(result.dimension_scores)   # {'reasoning': 0.7, 'factual_accuracy': 0.9, ...}
```

Run the bundled example:

```bash
python examples/example_usage.py
```

## CLI Usage

Evaluate a batch of responses from a JSON dataset:

```bash
python evaluate.py --input data/sample_eval_dataset.json \
    --json-out results.json --md-out results.md
```

Blend in an LLM judge (requires `ANTHROPIC_API_KEY` in your environment):

```bash
export ANTHROPIC_API_KEY=sk-...
python evaluate.py --input data/sample_eval_dataset.json --use-llm-judge
```

Dataset format — a JSON list of evaluation items:

```json
[
  {
    "id": "item-1",
    "prompt": "Explain why the sky is blue in under 50 words.",
    "response": "The sky is blue because of Rayleigh scattering...",
    "reference": "optional ground-truth passage",
    "expected_facts": ["optional list of atomic facts"],
    "constraints": [{"type": "max_words", "value": 50}],
    "required_points": ["optional explicit completeness checklist"]
  }
]
```

## The Five Metrics

| Metric | What it measures | Signal used |
|---|---|---|
| **Reasoning** | Logical structure, connective density, internal consistency | Step markers, connectives (`because`, `therefore`...), contradiction detection |
| **Factual Accuracy** | Whether claims match a reference or expected-facts checklist | Sentence-level lexical overlap against `reference` / `expected_facts` |
| **Instruction Following** | Whether the response obeys explicit constraints (length, format, required phrases) | Auto-extracted or explicit `constraints` checklist |
| **Hallucination Detection** | Unsupported specific claims (numbers, names, dates) | Claim extraction + reference grounding; hedged claims are treated as lower-risk |
| **Completeness** | Whether every part of a multi-part prompt was addressed | Auto-extracted sub-questions or explicit `required_points` checklist |

Each metric returns `None` when it doesn't have enough signal to score
confidently (e.g. factual accuracy with no `reference` or `expected_facts`
supplied) rather than silently guessing. The `Evaluator` re-normalizes weights
across whichever dimensions actually produced a score.

## Architecture

```
evaluator/
├── core.py                        # Evaluator, EvaluationInput, EvaluationResult
├── llm_judge.py                   # optional LLM-as-judge backend
├── report.py                      # JSON / Markdown report generation
├── utils.py                       # tokenization, similarity helpers
└── metrics/
    ├── reasoning.py
    ├── factual_accuracy.py
    ├── instruction_following.py
    ├── hallucination.py
    └── completeness.py
evaluate.py                        # CLI entry point
examples/example_usage.py          # minimal programmatic example
data/sample_eval_dataset.json      # sample dataset for the CLI
tests/                             # pytest suite, one file per metric + core
```

## Customizing Weights

```python
from evaluator import Evaluator

evaluator = Evaluator(weights={
    "reasoning": 0.30,
    "factual_accuracy": 0.30,
    "instruction_following": 0.15,
    "hallucination": 0.15,
    "completeness": 0.10,
})
```

Weights must sum to 1.0 across all five dimensions.

## Using the LLM Judge

Rule-based heuristics are fast and free but coarse. For higher-fidelity
scoring, `evaluator.llm_judge.LLMJudge` wraps the Anthropic API to have a
model directly grade each dimension, then blends that score with the
heuristic one:

```python
from evaluator import Evaluator

evaluator = Evaluator(use_llm_judge=True, llm_blend_ratio=0.7)  # 70% LLM, 30% heuristic
result = evaluator.evaluate(item)
```

If no API key is available, `Evaluator` falls back to heuristic-only scoring
automatically.

## Running Tests

```bash
pip install pytest pytest-cov
pytest -v --cov=evaluator
```

## Limitations

These are lexical/heuristic approximations, not learned entailment or
factuality models. They're designed to be fast, transparent, and
dependency-free — useful for regression testing, CI gates, and quick
triage — not as a substitute for careful human review or a fine-tuned
classifier in high-stakes settings. Scores in the `None` state are a
feature: the framework refuses to fabricate confidence it doesn't have.

## License

MIT — see [LICENSE](LICENSE).
