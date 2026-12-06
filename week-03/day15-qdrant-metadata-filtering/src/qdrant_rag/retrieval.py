"""Knowledge ingestion, semantic search, and category-filtered search."""

import json
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from qdrant_rag.database import COLLECTION_NAME
from qdrant_rag.embeddings import EmbeddingModel

DEFAULT_TOP_K = 3
KNOWLEDGE_FILE = Path(__file__).resolve().parents[2] / "data" / "knowledge.json"


def load_knowledge(path: Path = KNOWLEDGE_FILE) -> list[dict[str, Any]]:
    """Load knowledge records from the lesson's JSON file."""
    try:
        documents = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Knowledge file was not found: {path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Knowledge file contains invalid JSON: {path}") from error
    if not isinstance(documents, list) or not documents:
        raise ValueError("The knowledge base must be a non-empty JSON array.")
    for index, document in enumerate(documents, start=1):
        if not isinstance(document, dict) or not isinstance(document.get("text"), str) or not document["text"].strip():
            raise ValueError(f"Knowledge record {index} must contain non-empty text.")
        if not isinstance(document.get("category"), str) or not document["category"].strip():
            raise ValueError(f"Knowledge record {index} must contain a non-empty category.")
        if not isinstance(document.get("is_active"), bool):
            raise ValueError(f"Knowledge record {index} must contain a boolean is_active field.")
    return documents


def build_points(documents: list[dict[str, Any]], vectors: list[list[float]]) -> list[models.PointStruct]:
    """Pair each vector with its complete JSON record as the point payload."""
    if len(documents) != len(vectors):
        raise ValueError("There must be exactly one embedding vector for each document.")
    return [
        models.PointStruct(id=index, vector=vector, payload=document)
        for index, (document, vector) in enumerate(zip(documents, vectors, strict=True), start=1)
    ]


def ingest_knowledge(
    client: QdrantClient,
    embedder: EmbeddingModel,
    documents: list[dict[str, Any]],
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Embed the policy text and upsert points and their metadata into Qdrant."""
    if not documents:
        raise ValueError("The knowledge base is empty.")
    texts = [document["text"] for document in documents]
    vectors = embedder.embed_documents(texts)
    points = build_points(documents, vectors)
    try:
        client.upsert(collection_name=collection_name, points=points)
    except Exception as error:
        raise RuntimeError("Could not upload knowledge points to Qdrant.") from error
    return len(points)


def _format_results(points: list[Any]) -> list[dict[str, Any]]:
    return [
        {"text": point.payload.get("text", ""), "category": point.payload.get("category"),
         "is_active": point.payload.get("is_active"), "score": point.score}
        for point in points
        if point.payload is not None
    ]


def semantic_search(
    client: QdrantClient,
    embedder: EmbeddingModel,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    collection_name: str = COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Retrieve the top-K nearest vectors without a metadata filter."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    query_vector = embedder.embed_query(query)
    try:
        response = client.query_points(
            collection_name=collection_name, query=query_vector, limit=top_k, with_payload=True
        )
    except Exception as error:
        raise RuntimeError("Qdrant semantic search failed.") from error
    return _format_results(response.points)


def search_with_filter(
    client: QdrantClient,
    embedder: EmbeddingModel,
    query: str,
    query_filter: models.Filter | None = None,
    top_k: int = DEFAULT_TOP_K,
    collection_name: str = COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Retrieve the top-K nearest vectors subject to a Qdrant payload filter."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    query_vector = embedder.embed_query(query)
    try:
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            query_filter=query_filter,
        )
    except Exception as error:
        raise RuntimeError("Qdrant filtered semantic search failed.") from error
    return _format_results(response.points)


def category_filter(category: str) -> models.Filter:
    """Create an exact-match payload filter for the category field."""
    if not category.strip():
        raise ValueError("The category filter must not be empty.")
    return models.Filter(
        must=[models.FieldCondition(key="category", match=models.MatchValue(value=category))]
    )


def build_context(results: list[dict[str, Any]]) -> str:
    """Join retrieved text into context for Groq."""
    return "\n".join(result["text"] for result in results if result.get("text"))
