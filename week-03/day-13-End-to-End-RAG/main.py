"""Command-line entry point for the Employee Policy Assistant."""

import argparse

import numpy as np

from config import Settings, load_settings
from embeddings import EmbeddingModel
from generator import GeneratedAnswer, generate_answer
from knowledge_base import POLICY_DOCUMENTS
from retriever import retrieve_documents


def answer_question(
    question: str,
    settings: Settings,
    embedder: EmbeddingModel,
    document_vectors: np.ndarray,
) -> GeneratedAnswer:
    """Run query embedding, retrieval, and grounded answer generation."""
    query_vector = embedder.embed_query(question)
    results = retrieve_documents(
        query_vector,
        POLICY_DOCUMENTS,
        document_vectors,
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
    )
    from groq import Groq

    client = Groq(api_key=settings.groq_api_key)
    return generate_answer(question, results, client, settings.groq_model)


def main() -> None:
    """Run one-question or interactive command-line mode."""
    parser = argparse.ArgumentParser(description="Ask questions about employee policies.")
    parser.add_argument("question", nargs="?", help="A single question to answer.")
    args = parser.parse_args()
    try:
        settings = load_settings()
        embedder = EmbeddingModel(settings.embedding_model)
        document_vectors = embedder.embed_documents(
            [document.content for document in POLICY_DOCUMENTS]
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))

    if args.question:
        _ask_and_print(args.question, settings, embedder, document_vectors)
        return

    print("Ask about employee policies. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if question.casefold() in {"exit", "quit"}:
            print("Goodbye!")
            return
        if question:
            _ask_and_print(question, settings, embedder, document_vectors)


def _ask_and_print(
    question: str,
    settings: Settings,
    embedder: EmbeddingModel,
    document_vectors: np.ndarray,
) -> None:
    try:
        result = answer_question(question, settings, embedder, document_vectors)
        print(f"\nAnswer: {result.answer}")
        if result.sources:
            print("Sources:")
            for source in result.sources:
                print(f"- {source.source_id} (similarity: {source.score:.4f})")
    except (ValueError, RuntimeError) as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
