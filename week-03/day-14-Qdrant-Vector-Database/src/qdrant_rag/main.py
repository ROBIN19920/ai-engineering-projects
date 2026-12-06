"""Command-line orchestration for the Day 14 Qdrant RAG application."""

import argparse
import logging

from groq import Groq
from qdrant_client import QdrantClient

from qdrant_rag.config import Settings, load_settings
from qdrant_rag.database import COLLECTION_NAME, connect_to_qdrant, ensure_collection
from qdrant_rag.embeddings import EmbeddingModel
from qdrant_rag.generator import generate_answer
from qdrant_rag.retrieval import build_context, ingest_knowledge, load_knowledge, semantic_search

logger = logging.getLogger(__name__)


def answer_question(
    question: str,
    client: QdrantClient,
    embedder: EmbeddingModel,
    groq_client: Groq,
    groq_model: str,
) -> str:
    """Search the vector collection and generate an answer from retrieved context."""
    results = semantic_search(client, embedder, question, collection_name=COLLECTION_NAME)
    print("\nRetrieved documents:")
    for result in results:
        print(f"- {result['text']} (similarity: {result['score']:.4f})")
    return generate_answer(question, build_context(results), groq_client, groq_model)


def run(settings: Settings, question: str) -> str:
    """Prepare the Qdrant knowledge collection and answer one question."""
    client = connect_to_qdrant(settings)
    ensure_collection(client)
    embedder = EmbeddingModel()
    documents = load_knowledge()
    count = ingest_knowledge(client, embedder, documents)
    logger.info("Upserted %d knowledge documents.", count)
    groq_client = Groq(api_key=settings.groq_api_key)
    return answer_question(question, client, embedder, groq_client, settings.groq_model)


def main() -> None:
    """Read a question from the command line and run the RAG workflow."""
    parser = argparse.ArgumentParser(description="Ask questions about the employee knowledge base.")
    parser.add_argument("question", nargs="?", default="How many days of paid leave do employees receive?")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        answer = run(load_settings(), args.question)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    print(f"\nAnswer: {answer}")


if __name__ == "__main__":
    main()
