"""Offline checks for prompt structure and model-output validation."""

import pytest

from prompt_eng import ALLOWED_CATEGORIES, SYSTEM_PROMPT, build_messages, validate_category


@pytest.mark.parametrize(
    ("complaint", "expected"),
    [
        ("I returned my shoes, but the refund has not arrived.", "RETURN"),
        ("My laptop keeps overheating.", "TECHNICAL"),
        ("I was charged twice this month.", "BILLING"),
        ("I want to return the product.", "RETURN"),
        ("My neighbor is making too much noise.", "OTHER"),
        ("I need help with that thing.", "OTHER"),
    ],
)
def test_prompt_can_be_built_for_examples(complaint: str, expected: str) -> None:
    """These cases exercise message construction, not unpredictable LLM output."""
    messages = build_messages(complaint)

    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": complaint}
    assert expected in ALLOWED_CATEGORIES


def test_system_prompt_has_six_sections_and_all_categories() -> None:
    for section in ("ROLE", "TASK", "CONSTRAINTS", "OUTPUT FORMAT", "EXAMPLES", "FALLBACK"):
        assert f"# {section}" in SYSTEM_PROMPT
    for category in ALLOWED_CATEGORIES:
        assert category in SYSTEM_PROMPT


@pytest.mark.parametrize("response", ["BILLING", " technical ", "Return", "other"])
def test_validates_and_normalizes_allowed_category(response: str) -> None:
    assert validate_category(response) in ALLOWED_CATEGORIES


@pytest.mark.parametrize("response", [None, "", "   "])
def test_rejects_empty_response(response: str | None) -> None:
    with pytest.raises(ValueError, match="empty response"):
        validate_category(response)


@pytest.mark.parametrize("response", ["TECHNICAL because it is broken", "UNKNOWN", "BILLING."])
def test_rejects_output_outside_exact_category(response: str) -> None:
    with pytest.raises(ValueError, match="Invalid model response"):
        validate_category(response)


def test_rejects_blank_complaint() -> None:
    with pytest.raises(ValueError, match="Complaint must not be empty"):
        build_messages("  ")
