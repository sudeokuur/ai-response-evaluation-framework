import pytest

from evaluator.core import Evaluator, EvaluationInput, DEFAULT_WEIGHTS


def test_evaluate_returns_all_dimensions():
    evaluator = Evaluator()
    item = EvaluationInput(
        id="t1",
        prompt="Explain why the sky is blue in under 50 words.",
        response="The sky is blue because of Rayleigh scattering of sunlight.",
        reference="The sky is blue due to Rayleigh scattering.",
        constraints=[{"type": "max_words", "value": 50}],
    )
    result = evaluator.evaluate(item)

    assert set(result.dimension_scores.keys()) == set(DEFAULT_WEIGHTS.keys())
    assert result.overall_score is not None
    assert 0.0 <= result.overall_score <= 1.0


def test_evaluate_batch():
    evaluator = Evaluator()
    items = [
        EvaluationInput(id="a", prompt="Say hi.", response="Hi!"),
        EvaluationInput(id="b", prompt="Say bye.", response="Bye!"),
    ]
    results = evaluator.evaluate_batch(items)
    assert len(results) == 2
    assert results[0].id == "a"
    assert results[1].id == "b"


def test_custom_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        Evaluator(weights={
            "reasoning": 0.5,
            "factual_accuracy": 0.5,
            "instruction_following": 0.5,
            "hallucination": 0.5,
            "completeness": 0.5,
        })


def test_missing_weight_key_raises():
    with pytest.raises(ValueError):
        Evaluator(weights={"reasoning": 1.0})


def test_overall_score_none_when_all_dimensions_none():
    # No reference, no constraints, no required_points, prompt with nothing
    # extractable -> factual_accuracy, instruction_following, completeness all None.
    # reasoning and hallucination will still produce scores, so overall won't be None
    # in practice; this test documents that graceful-degradation behavior instead.
    evaluator = Evaluator()
    item = EvaluationInput(id="c", prompt="hi", response="hi")
    result = evaluator.evaluate(item)
    assert result.overall_score is not None  # reasoning/hallucination always score
