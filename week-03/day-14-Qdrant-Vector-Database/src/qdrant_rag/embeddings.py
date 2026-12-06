"""Reusable Sentence Transformers embedding model."""

from collections.abc import Sequence

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
VECTOR_SIZE = 384


class EmbeddingModel:
    """Load the lesson's encoder once and use it for documents and queries."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        if not model_name.strip():
            raise ValueError("The embedding model name must not be empty.")
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as error:
            raise RuntimeError("Could not load the Sentence Transformers embedding model.") from error

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a non-empty sequence of documents as Qdrant-ready vectors."""
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Documents must contain non-empty text.")
        try:
            vectors = self._model.encode(list(texts), convert_to_numpy=True)
        except Exception as error:
            raise RuntimeError("Could not generate document embeddings.") from error
        if vectors.ndim != 2 or vectors.shape != (len(texts), VECTOR_SIZE):
            raise ValueError(f"Expected {len(texts)} embeddings with {VECTOR_SIZE} dimensions.")
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        """Encode one query as a Qdrant-ready vector."""
        if not query.strip():
            raise ValueError("The query must not be empty.")
        try:
            vector = self._model.encode(query, convert_to_numpy=True)
        except Exception as error:
            raise RuntimeError("Could not generate the query embedding.") from error
        if vector.ndim != 1 or vector.size != VECTOR_SIZE:
            raise ValueError(f"Expected a query embedding with {VECTOR_SIZE} dimensions.")
        return vector.tolist()
