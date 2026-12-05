"""Semantic ranking and thresholded retrieval for policy documents."""

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

from embeddings import cosine_similarity
from knowledge_base import Document


@dataclass(frozen=True)
class RetrievalResult:
    """A ranked document and its cosine similarity score."""

    source_id: str
    content: str
    score: float


def retrieve_documents(
    query_vector: np.ndarray,
    documents: Sequence[Document],
    document_vectors: np.ndarray,
    top_k: int = 3,
    similarity_threshold: float = 0.25,
) -> list[RetrievalResult]:
    """Rank documents, filter by threshold, and return at most top_k results."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not -1 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between -1 and 1.")
    query_vector = np.asarray(query_vector, dtype=float)
    document_vectors = np.asarray(document_vectors, dtype=float)
    if query_vector.ndim != 1 or query_vector.size == 0:
        raise ValueError("The query vector must be a non-empty one-dimensional vector.")
    if document_vectors.ndim != 2 or document_vectors.shape[0] != len(documents):
        raise ValueError("Document vectors must have one row per document.")
    if document_vectors.shape[1] != query_vector.size:
        raise ValueError("Query and document vectors must have matching dimensions.")
    if not documents:
        return []

    results = [
        RetrievalResult(
            source_id=document.source_id,
            content=document.content,
            score=cosine_similarity(query_vector, vector),
        )
        for document, vector in zip(documents, document_vectors, strict=True)
    ]
    eligible = (result for result in results if result.score >= similarity_threshold)
    return sorted(eligible, key=lambda result: result.score, reverse=True)[:top_k]
