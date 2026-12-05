"""Tests for grounded generation and the no-context path."""

from unittest.mock import Mock

from generator import NO_CONTEXT_MESSAGE, generate_answer
from retriever import RetrievalResult


def test_no_context_returns_message_without_calling_groq() -> None:
    client = Mock()
    response = generate_answer("What is the bonus?", [], client, "test-model")
    assert response.answer == NO_CONTEXT_MESSAGE
    client.chat.completions.create.assert_not_called()


def test_retrieved_context_is_sent_to_groq() -> None:
    client = Mock()
    client.chat.completions.create.return_value.choices = [
        Mock(message=Mock(content="Employees receive 24 days."))
    ]
    source = RetrievalResult("leave-policy", "Employees receive 24 days of paid leave.", 0.91)
    response = generate_answer("How much leave?", [source], client, "test-model")
    assert response.answer == "Employees receive 24 days."
    assert response.sources == (source,)
    messages = client.chat.completions.create.call_args.kwargs["messages"]
    assert "leave-policy" in messages[0]["content"]
