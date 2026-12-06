"""Tests for context-grounded Groq prompt construction."""

from unittest.mock import Mock

from qdrant_rag.generator import UNKNOWN_ANSWER, build_messages, generate_answer


def test_prompt_includes_question_context_and_fallback_instruction() -> None:
    messages = build_messages("How much leave?", "24 days paid leave")
    assert messages[1]["content"] == "How much leave?"
    assert "24 days paid leave" in messages[0]["content"]
    assert UNKNOWN_ANSWER in messages[0]["content"]


def test_empty_context_returns_fallback_without_calling_groq() -> None:
    client = Mock()
    assert generate_answer("Question?", "", client) == UNKNOWN_ANSWER
    client.chat.completions.create.assert_not_called()


def test_generation_returns_groq_response() -> None:
    client = Mock()
    client.chat.completions.create.return_value.choices = [Mock(message=Mock(content="24 days."))]
    assert generate_answer("How much leave?", "24 days paid leave", client) == "24 days."
    assert client.chat.completions.create.call_args.kwargs["model"] == "openai/gpt-oss-120b"


def test_generation_uses_configured_model() -> None:
    client = Mock()
    client.chat.completions.create.return_value.choices = [Mock(message=Mock(content="24 days."))]
    generate_answer("How much leave?", "24 days paid leave", client, model="configured-model")
    assert client.chat.completions.create.call_args.kwargs["model"] == "configured-model"
