from evaluator.metrics.completeness import evaluate_completeness


def test_fully_addressed_required_points():
    response = "Paris is the capital of France. A famous landmark there is the Eiffel Tower."
    required_points = ["capital of France", "famous landmark"]
    result = evaluate_completeness(response, required_points=required_points)
    assert result["score"] == 1.0


def test_partially_addressed_required_points():
    response = "Paris is the capital of France."
    required_points = ["capital of France", "famous landmark in France"]
    result = evaluate_completeness(response, required_points=required_points)
    assert 0.0 <= result["score"] < 1.0


def test_no_requirements_returns_none():
    result = evaluate_completeness("Some answer.", prompt="Tell me something.")
    assert result["score"] is None
