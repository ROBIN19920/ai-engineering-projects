"""A small keyword-based RAG example using a manually defined knowledge base."""

import os

from dotenv import load_dotenv
from groq import APIError, Groq

MODEL = "openai/gpt-oss-120b"

# This deliberately tiny knowledge base makes the retrieval step easy to inspect.
KNOWLEDGE_BASE = {
    "age": "Maya Chen is 32 years old.",
    "net worth": "Maya Chen's net worth is estimated at $4 million.",
}


def _create_client() -> Groq:
    """Load the API key and create a Groq client."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to a .env file before asking questions."
        )
    return Groq(api_key=api_key)


def retrieve_info(question: str) -> str | None:
    """Return all knowledge-base facts whose keywords appear in question."""
    normalized_question = question.casefold()
    matching_facts = [
        information
        for keyword, information in KNOWLEDGE_BASE.items()
        if keyword in normalized_question
    ]
    if not matching_facts:
        return None
    return "\n".join(matching_facts)


def ask_llm(question: str) -> str:
    """Retrieve context and ask Groq to answer using only that context."""
    context = retrieve_info(question)
    if context is None:
        return "I don't have relevant information to answer that question."

    client = _create_client()
    system_message = (
        "Answer the user's question using only the context below. "
        "If the context does not contain the answer, say you do not know. "
        "Do not make up facts or hallucinate.\n\n"
        f"Context:\n{context}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": question},
            ],
        )
    except APIError as error:
        # Avoid printing provider exception details, which could contain sensitive data.
        raise RuntimeError("The Groq request failed. Check your connection and API access.") from error

    answer = response.choices[0].message.content
    return answer or "The model returned an empty answer."


def run_interactive() -> None:
    """Ask questions until the user enters an exit command."""
    print("Ask about Maya Chen's age or net worth. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return

        if question.casefold() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if not question:
            continue

        try:
            print(ask_llm(question))
        except (ValueError, RuntimeError) as error:
            print(f"Error: {error}")
