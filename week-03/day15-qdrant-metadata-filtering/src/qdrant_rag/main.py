"""Run the Day 15 Qdrant metadata-filtering RAG example."""

import argparse
import logging

from groq import Groq
from qdrant_client import models

from qdrant_rag.config import load_settings
from qdrant_rag.database import COLLECTION_NAME, connect_to_qdrant, create_collection
from qdrant_rag.embeddings import EmbeddingModel
from qdrant_rag.generator import ask_llm
from qdrant_rag.retrieval import build_context, category_filter, ingest_knowledge, load_knowledge, search_with_filter, semantic_search

logger = logging.getLogger(__name__)


def display_results(results: list[dict], heading: str) -> None:
    print(f"\n{heading}")
    if not results:
        print("No matching documents found.")
        return
    for result in results:
        print(f"Score: {result['score']:.3f} | Category: {result['category']}")
        print(result["text"])
        print()


def run(question: str, category: str | None = None) -> str:
    """Create and populate the collection, retrieve context, and ask Groq."""
    settings = load_settings()
    client = connect_to_qdrant(settings)
    create_collection(client)

    embedder = EmbeddingModel()
    documents = load_knowledge()
    uploaded = ingest_knowledge(client, embedder, documents)
    logger.info("Uploaded %d knowledge documents to Qdrant.", uploaded)

    if category:
        query_filter = category_filter(category)
        results = search_with_filter(client, embedder, question, query_filter, top_k=3)
        display_results(results, f"Filtered search results (category: {category}):")
    else:
        results = semantic_search(client, embedder, question, top_k=3)
        display_results(results, "Semantic search results:")

    context = build_context(results)
    groq_client = Groq(api_key=settings.groq_api_key)
    return ask_llm(question, context, groq_client, settings.groq_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the employee knowledge base with Qdrant.")
    parser.add_argument("question", nargs="?", default="How many vacation days do I get?")
    parser.add_argument("--category", help="Limit semantic retrieval to a category, e.g. reimbursement.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        answer = run(args.question, args.category)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        parser.error(str(error))
    print("\nFinal Answer:")
    print(answer)


if __name__ == "__main__":
    main()
