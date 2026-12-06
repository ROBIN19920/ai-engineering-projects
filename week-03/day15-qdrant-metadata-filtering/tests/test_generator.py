from types import SimpleNamespace

from qdrant_rag.generator import UNKNOWN_ANSWER, ask_llm


class FakeGroq:
    def __init__(self, content):
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )
        self.content = content
        self.call_args = None

    def create(self, **kwargs):
        self.call_args = kwargs
        message = SimpleNamespace(content=self.content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])


def test_ask_llm_uses_context_in_prompt():
    client = FakeGroq("Employees receive 24 days of paid leave.")

    answer = ask_llm("How many leave days?", "Employees receive 24 days of paid leave.", client)

    assert answer == "Employees receive 24 days of paid leave."
    assert "Employees receive 24 days" in client.call_args["messages"][0]["content"]
    assert client.call_args["model"] == "openai/gpt-oss-120b"


def test_ask_llm_returns_fallback_without_context_and_skips_api():
    client = FakeGroq("This should not be used")

    answer = ask_llm("What is the policy?", "  ", client)

    assert answer == UNKNOWN_ANSWER
    assert client.call_args is None
