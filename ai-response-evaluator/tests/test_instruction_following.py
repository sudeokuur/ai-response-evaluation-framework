from evaluator.metrics.instruction_following import (
    evaluate_instruction_following,
    extract_constraints_from_prompt,
)


def test_max_words_constraint_pass_and_fail():
    prompt = "Summarize this in under 5 words."
    short_response = "Cats are small mammals."
    long_response = "Cats are wonderful small furry mammals that many people love."

    good = evaluate_instruction_following(short_response, prompt=prompt)
    bad = evaluate_instruction_following(long_response, prompt=prompt)

    assert good["score"] == 1.0
    assert bad["score"] == 0.0


def test_bullet_list_format_constraint():
    constraints = [{"type": "format", "value": "bullet_list"}]
    with_bullets = "- point one\n- point two"
    without_bullets = "point one, point two"

    good = evaluate_instruction_following(with_bullets, constraints=constraints)
    bad = evaluate_instruction_following(without_bullets, constraints=constraints)

    assert good["score"] == 1.0
    assert bad["score"] == 0.0


def test_must_include_constraint():
    constraints = [{"type": "must_include", "value": "disclaimer"}]
    result = evaluate_instruction_following("This is not financial advice, just a disclaimer.",
                                             constraints=constraints)
    assert result["score"] == 1.0


def test_no_constraints_returns_none():
    result = evaluate_instruction_following("Some response.", prompt="Tell me a fact.")
    assert result["score"] is None


def test_extract_constraints_from_prompt():
    constraints = extract_constraints_from_prompt("Answer in under 20 words and use a bulleted list.")
    types = {c["type"] for c in constraints}
    assert "max_words" in types
