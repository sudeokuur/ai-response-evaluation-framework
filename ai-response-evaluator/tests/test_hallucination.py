from evaluator.metrics.hallucination import evaluate_hallucination


def test_supported_claims_score_high():
    reference = "The Eiffel Tower was completed in 1889 and stands in Paris, France."
    response = "The Eiffel Tower was completed in 1889 in Paris."
    result = evaluate_hallucination(response, reference=reference)
    assert result["score"] > 0.5


def test_unsupported_specific_claim_flagged():
    reference = "The Eiffel Tower was completed in 1889 and stands in Paris, France."
    response = "The Eiffel Tower was designed by Gustav Meyer in 1723 using 42,000 tons of chocolate."
    result = evaluate_hallucination(response, reference=reference)
    assert result["score"] < 0.6
    assert len(result["flagged_sentences"]) >= 1


def test_hedged_claims_are_not_flagged():
    reference = "The Eiffel Tower was completed in 1889."
    response = "I'm not sure, but I believe it might have been built around 1890."
    result = evaluate_hallucination(response, reference=reference)
    assert result["flagged_sentences"] == []


def test_empty_response():
    result = evaluate_hallucination("", reference="Some reference.")
    assert result["score"] is None
