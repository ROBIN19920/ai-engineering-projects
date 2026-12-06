"""Tests for reusable document and query embeddings."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from qdrant_rag.embeddings import EmbeddingModel


@patch("qdrant_rag.embeddings.SentenceTransformer")
def test_embed_documents_returns_qdrant_ready_vectors(model_class: Mock) -> None:
    model_class.return_value.encode.return_value = np.ones((2, 384))
    embedder = EmbeddingModel()
    vectors = embedder.embed_documents(["alpha", "beta"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    model_class.assert_called_once_with("all-MiniLM-L6-v2")


@patch("qdrant_rag.embeddings.SentenceTransformer")
def test_empty_document_input_is_rejected(model_class: Mock) -> None:
    embedder = EmbeddingModel()
    with pytest.raises(ValueError, match="non-empty"):
        embedder.embed_documents([])
    model_class.return_value.encode.assert_not_called()
