"""Knowledge file ingestion and top-K semantic retrieval in Qdrant."""

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from qdrant_rag.database import COLLECTION_NAME
from qdrant_rag.embeddings import EmbeddingModel

DEFAULT_TOP_K = 3
KNOWLEDGE_FILE = Path(__file__).resolve().parents[2] / "data" / "knowledge.txt"


def load_knowledge(path: Path = KNOWLEDGE_FILE) -> list[str]:
    """Return non-empty lines from the knowledge file."""
    try:
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Knowledge file was not found: {path}") from error


def build_points(documents: list[str], vectors: list[list[float]]) -> list[models.PointStruct]:
    """Pair each document and vector using its stable one-based integer ID."""
    if len(documents) != len(vectors):
        raise ValueError("There must be exactly one embedding vector for each document.")
    return [
        models.PointStruct(id=index, vector=vector, payload={"text": document})
        for index, (document, vector) in enumerate(zip(documents, vectors, strict=True), start=1)
    ]


def ingest_knowledge(
    client: QdrantClient,
    embedder: EmbeddingModel,
    documents: list[str],
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Embed and upsert knowledge points; stable IDs make reruns overwrite safely."""
    if not documents:
        raise ValueError("The knowledge base is empty.")
    vectors = embedder.embed_documents(documents)
    points = build_points(documents, vectors)
    try:
        client.upsert(collection_name=collection_name, points=points)
    except Exception as error:
        raise RuntimeError("Could not upload knowledge points to Qdrant.") from error
    return len(points)


def semantic_search(
    client: QdrantClient,
    embedder: EmbeddingModel,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    collection_name: str = COLLECTION_NAME,
) -> list[dict[str, Any]]:
    """Return the top matching payloads and Qdrant cosine similarity scores."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    query_vector = embedder.embed_query(query)
    try:
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
    except Exception as error:
        raise RuntimeError("Qdrant semantic search failed.") from error
    return [
        {"text": point.payload.get("text", ""), "score": point.score}
        for point in response.points
        if point.payload is not None
    ]


def build_context(results: list[dict[str, Any]]) -> str:
    """Join retrieved text into the context sent to the language model."""
    return "\n".join(result["text"] for result in results if result.get("text"))
