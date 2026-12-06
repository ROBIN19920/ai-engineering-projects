"""Generate a context-grounded answer using the Groq API."""

from groq import APIError, Groq

GROQ_MODEL = "openai/gpt-oss-120b"
UNKNOWN_ANSWER = "I don't know based on the provided information."


def ask_llm(question: str, context: str, groq_client: Groq, model: str = GROQ_MODEL) -> str:
    """Answer the question using only the retrieved context."""
    if not question.strip():
        raise ValueError("The question must not be empty.")
    if not context.strip():
        return UNKNOWN_ANSWER
    prompt = f'''Answer the question using only the information provided below.

Context:
{context}

Question:
{question}

If the answer is not present in the context, say:
"{UNKNOWN_ANSWER}"
'''
    try:
        response = groq_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
    except APIError as error:
        raise RuntimeError("The Groq request failed. Check your connection and API access.") from error
    answer = response.choices[0].message.content
    return answer.strip() if answer else UNKNOWN_ANSWER
