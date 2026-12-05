"""Sentence embedding generation and vector validation."""

from collections.abc import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Reusable wrapper around a Sentence Transformers encoder."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        if not model_name.strip():
            raise ValueError("The embedding model name must not be empty.")
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode multiple non-empty documents as a 2D NumPy array."""
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("Documents must contain non-empty text.")
        vectors = np.asarray(self.model.encode(list(texts), convert_to_numpy=True), dtype=float)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("The embedding model returned an invalid document matrix.")
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        """Encode one non-empty query as a 1D NumPy vector."""
        if not query.strip():
            raise ValueError("The query must not be empty.")
        vector = np.asarray(self.model.encode(query, convert_to_numpy=True), dtype=float)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("The embedding model returned an invalid query vector.")
        return vector


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Return cosine similarity for two finite, non-zero vectors."""
    vector_a = np.asarray(vector_a, dtype=float)
    vector_b = np.asarray(vector_b, dtype=float)
    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Cosine similarity expects one-dimensional vectors.")
    if vector_a.size == 0 or vector_a.shape != vector_b.shape:
        raise ValueError("Vectors must be non-empty and have matching dimensions.")
    if not np.isfinite(vector_a).all() or not np.isfinite(vector_b).all():
        raise ValueError("Vectors must contain only finite values.")
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector.")
    return float(np.dot(vector_a, vector_b) / denominator)
