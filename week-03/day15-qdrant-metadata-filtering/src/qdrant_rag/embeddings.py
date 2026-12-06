"""Sentence Transformers embeddings used by the Day 15 lesson."""

from collections.abc import Sequence

from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_SIZE = 384


class EmbeddingModel:
    """Load the embedding model once and encode documents and queries."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        if not model_name.strip():
            raise ValueError("The embedding model name must not be empty.")
        try:
            self._model = SentenceTransformer(model_name)
        except Exception as error:
            raise RuntimeError("Could not load the Sentence Transformers embedding model.") from error

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Documents must contain non-empty text.")
        try:
            vectors = self._model.encode(list(texts), convert_to_numpy=True)
        except Exception as error:
            raise RuntimeError("Could not generate document embeddings.") from error
        if vectors.ndim != 2 or vectors.shape != (len(texts), EMBEDDING_SIZE):
            raise ValueError(f"Expected {len(texts)} embeddings with {EMBEDDING_SIZE} dimensions.")
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("The query must not be empty.")
        try:
            vector = self._model.encode(query, convert_to_numpy=True)
        except Exception as error:
            raise RuntimeError("Could not generate the query embedding.") from error
        if vector.ndim != 1 or vector.size != EMBEDDING_SIZE:
            raise ValueError(f"Expected a query embedding with {EMBEDDING_SIZE} dimensions.")
        return vector.tolist()
