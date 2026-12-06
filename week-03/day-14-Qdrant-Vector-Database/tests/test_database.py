"""Tests for Qdrant collection setup and compatibility checks."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from qdrant_client.http import models

from qdrant_rag.database import VECTOR_SIZE, ensure_collection


def test_missing_collection_is_created_with_cosine_vectors() -> None:
    client = Mock()
    client.collection_exists.return_value = False
    ensure_collection(client)
    client.create_collection.assert_called_once()
    vectors = client.create_collection.call_args.kwargs["vectors_config"]
    assert vectors.size == VECTOR_SIZE
    assert vectors.distance == models.Distance.COSINE


def test_compatible_existing_collection_is_reused() -> None:
    client = Mock()
    client.collection_exists.return_value = True
    params = SimpleNamespace(vectors=SimpleNamespace(size=VECTOR_SIZE, distance=models.Distance.COSINE))
    client.get_collection.return_value = SimpleNamespace(config=SimpleNamespace(params=params))
    ensure_collection(client)
    client.create_collection.assert_not_called()


def test_incompatible_collection_is_not_destroyed() -> None:
    client = Mock()
    client.collection_exists.return_value = True
    params = SimpleNamespace(vectors=SimpleNamespace(size=12, distance=models.Distance.COSINE))
    client.get_collection.return_value = SimpleNamespace(config=SimpleNamespace(params=params))
    with pytest.raises(ValueError, match="incompatible"):
        ensure_collection(client)
    client.delete_collection.assert_not_called()
