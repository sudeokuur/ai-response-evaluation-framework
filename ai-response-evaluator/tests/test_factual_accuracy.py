from evaluator.metrics.factual_accuracy import evaluate_factual_accuracy


def test_returns_none_when_no_reference_or_facts():
    result = evaluate_factual_accuracy("The sky is blue.")
    assert result["score"] is None


def test_high_overlap_with_reference_scores_well():
    reference = "The Eiffel Tower is located in Paris, France, and was completed in 1889."
    response = "The Eiffel Tower is located in Paris, France."
    result = evaluate_factual_accuracy(response, reference=reference)
    assert result["score"] > 0.5


def test_unrelated_response_scores_low_against_reference():
    reference = "The Eiffel Tower is located in Paris, France, and was completed in 1889."
    response = "Bananas are a great source of potassium and grow in tropical climates."
    result = evaluate_factual_accuracy(response, reference=reference)
    assert result["score"] < 0.5


def test_expected_facts_checklist():
    response = "Paris is the capital of France and home to the Eiffel Tower."
    facts = ["Paris is the capital of France", "The Louvre is a famous museum"]
    result = evaluate_factual_accuracy(response, expected_facts=facts)
    assert result["score"] is not None
    assert len(result["sub_scores"]["missing_facts"]) == 1
