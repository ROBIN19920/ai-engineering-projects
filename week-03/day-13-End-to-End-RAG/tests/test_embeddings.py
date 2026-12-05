"""Tests for embedding input checks and cosine similarity."""

import numpy as np
import pytest

from embeddings import cosine_similarity


def test_cosine_similarity_for_identical_vectors() -> None:
    assert cosine_similarity(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "left,right",
    [(np.array([1, 2]), np.array([1])), (np.array([[1, 2]]), np.array([1, 2])), (np.zeros(2), np.ones(2))],
)
def test_cosine_similarity_rejects_invalid_vectors(left: np.ndarray, right: np.ndarray) -> None:
    with pytest.raises(ValueError):
        cosine_similarity(left, right)
