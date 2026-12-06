"""Tests for knowledge loading, Qdrant point building, and result handling."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from qdrant_rag.retrieval import (
    build_context,
    build_points,
    ingest_knowledge,
    load_knowledge,
    semantic_search,
)


def test_load_knowledge_skips_empty_lines(tmp_path: Path) -> None:
    knowledge_file = tmp_path / "knowledge.txt"
    knowledge_file.write_text("one\n\n two \n", encoding="utf-8")
    assert load_knowledge(knowledge_file) == ["one", "two"]


def test_build_points_assigns_stable_ids_and_text_payloads() -> None:
    points = build_points(["first", "second"], [[0.1], [0.2]])
    assert [(point.id, point.payload["text"]) for point in points] == [(1, "first"), (2, "second")]


def test_build_points_rejects_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="one embedding"):
        build_points(["first"], [])


def test_ingestion_rejects_empty_knowledge() -> None:
    with pytest.raises(ValueError, match="knowledge base is empty"):
        ingest_knowledge(Mock(), Mock(), [])


def test_semantic_search_returns_payload_text_and_scores() -> None:
    client = Mock()
    client.query_points.return_value.points = [Mock(payload={"text": "matched"}, score=0.87)]
    embedder = Mock()
    embedder.embed_query.return_value = [0.1] * 384
    results = semantic_search(client, embedder, "question")
    assert results == [{"text": "matched", "score": 0.87}]
    assert client.query_points.call_args.kwargs["limit"] == 3


def test_build_context_joins_retrieved_text() -> None:
    assert build_context([{"text": "first"}, {"text": "second"}]) == "first\nsecond"
