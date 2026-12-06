"""Groq response generation grounded in retrieved policy context."""

from groq import APIError, Groq

GROQ_MODEL = "openai/gpt-oss-120b"
UNKNOWN_ANSWER = "I don't know based on the provided information."


def build_messages(question: str, context: str) -> list[dict[str, str]]:
    """Build messages that constrain the answer to the supplied context."""
    if not question.strip():
        raise ValueError("The question must not be empty.")
    system_prompt = (
        "Answer the user's question exclusively using the supplied context. "
        f'If the context does not contain the answer, reply exactly: "{UNKNOWN_ANSWER}".\n\n'
        f"Context:\n<context>\n{context}\n</context>"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]


def generate_answer(
    question: str, context: str, client: Groq, model: str = GROQ_MODEL
) -> str:
    """Request a context-grounded answer from the configured Groq model."""
    if not context.strip():
        return UNKNOWN_ANSWER
    messages = build_messages(question, context)
    try:
        response = client.chat.completions.create(model=model, messages=messages)
    except APIError as error:
        raise RuntimeError("The Groq request failed. Check your connection and API access.") from error
    answer = response.choices[0].message.content
    return answer.strip() if answer else UNKNOWN_ANSWER
