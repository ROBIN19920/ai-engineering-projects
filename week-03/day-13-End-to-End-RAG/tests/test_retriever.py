"""Tests for semantic ranking, top-k, and threshold behavior."""

import numpy as np
import pytest

from knowledge_base import Document
from retriever import retrieve_documents


DOCS = [Document("x", "x"), Document("y", "y"), Document("z", "z")]
VECTORS = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])


def test_results_are_ranked_and_limited_to_top_k() -> None:
    results = retrieve_documents(np.array([1.0, 0.0]), DOCS, VECTORS, top_k=2, similarity_threshold=0)
    assert [result.source_id for result in results] == ["x", "y"]


def test_similarity_threshold_filters_low_scores() -> None:
    results = retrieve_documents(np.array([1.0, 0.0]), DOCS, VECTORS, similarity_threshold=0.9)
    assert [result.source_id for result in results] == ["x"]


def test_empty_collection_returns_no_results() -> None:
    assert retrieve_documents(np.array([1.0, 0.0]), [], np.empty((0, 2))) == []


def test_invalid_vector_dimensions_raise_value_error() -> None:
    with pytest.raises(ValueError, match="matching dimensions"):
        retrieve_documents(np.array([1.0, 0.0, 0.0]), DOCS, VECTORS)
