from evaluator.metrics.reasoning import evaluate_reasoning


def test_structured_reasoning_scores_higher_than_flat_statement():
    structured = (
        "First, we know that water boils at 100C at sea level. "
        "Second, at higher altitude the air pressure drops. "
        "Therefore, water boils at a lower temperature at altitude."
    )
    flat = "Water boils at a lower temperature at altitude."

    r1 = evaluate_reasoning(structured, prompt="Explain why water boils faster at altitude.")
    r2 = evaluate_reasoning(flat, prompt="Explain why water boils faster at altitude.")

    assert r1["score"] > r2["score"]


def test_empty_response_scores_zero():
    result = evaluate_reasoning("", prompt="Explain something.")
    assert result["score"] == 0.0


def test_returns_expected_keys():
    result = evaluate_reasoning("Because A, therefore B.", prompt="Why?")
    assert "score" in result
    assert "sub_scores" in result
    assert "notes" in result
