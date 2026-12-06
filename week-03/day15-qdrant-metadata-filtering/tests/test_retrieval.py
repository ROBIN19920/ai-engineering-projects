import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from qdrant_client import models

from qdrant_rag.retrieval import build_context, build_points, category_filter, load_knowledge, search_with_filter, semantic_search


def test_load_knowledge_reads_json_records(tmp_path: Path):
    source = tmp_path / "knowledge.json"
    source.write_text(json.dumps([
        {"text": "Policy text", "category": "leave", "is_active": True}
    ]), encoding="utf-8")

    documents = load_knowledge(source)

    assert documents == [{"text": "Policy text", "category": "leave", "is_active": True}]


def test_load_knowledge_rejects_invalid_record(tmp_path: Path):
    source = tmp_path / "knowledge.json"
    source.write_text('[{"text": "Only text"}]', encoding="utf-8")

    with pytest.raises(ValueError, match="category"):
        load_knowledge(source)


def test_build_points_preserves_metadata_and_ids():
    docs = [
        {"text": "Leave policy", "category": "leave", "is_active": True},
        {"text": "Internet claim", "category": "reimbursement", "is_active": True},
    ]

    points = build_points(docs, [[0.1] * 384, [0.2] * 384])

    assert [point.id for point in points] == [1, 2]
    assert points[1].payload == docs[1]


def test_build_points_requires_matching_document_and_vector_counts():
    with pytest.raises(ValueError, match="one embedding"):
        build_points([{"text": "A"}], [])


def test_category_filter_is_exact_match():
    query_filter = category_filter("reimbursement")

    condition = query_filter.must[0]
    assert condition.key == "category"
    assert condition.match == models.MatchValue(value="reimbursement")


def test_category_filter_rejects_empty_category():
    with pytest.raises(ValueError, match="must not be empty"):
        category_filter(" ")


def test_search_with_filter_passes_filter_to_qdrant():
    expected_filter = category_filter("reimbursement")
    point = SimpleNamespace(payload={"text": "Internet claim", "category": "reimbursement", "is_active": True}, score=0.91)

    class FakeEmbedder:
        def embed_query(self, query):
            return [0.0] * 384

    class FakeClient:
        def query_points(self, **kwargs):
            assert kwargs["query_filter"] == expected_filter
            assert kwargs["limit"] == 3
            return SimpleNamespace(points=[point])

    results = search_with_filter(FakeClient(), FakeEmbedder(), "internet", expected_filter)

    assert results[0]["category"] == "reimbursement"
    assert results[0]["score"] == 0.91


def test_semantic_search_uses_top_k_without_filter():
    point = SimpleNamespace(payload={"text": "Leave policy", "category": "leave", "is_active": True}, score=0.8)

    class FakeEmbedder:
        def embed_query(self, query):
            return [0.0] * 384

    class FakeClient:
        def query_points(self, **kwargs):
            assert kwargs["limit"] == 2
            assert kwargs["query_filter"] is None
            return SimpleNamespace(points=[point])

    assert len(semantic_search(FakeClient(), FakeEmbedder(), "leave", top_k=2)) == 1


def test_build_context_joins_retrieved_text():
    context = build_context([
        {"text": "First policy", "score": 0.9},
        {"text": "Second policy", "score": 0.8},
    ])

    assert context == "First policy\nSecond policy"
