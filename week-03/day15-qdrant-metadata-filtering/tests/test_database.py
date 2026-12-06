from types import SimpleNamespace

from qdrant_client import models

from qdrant_rag.database import COLLECTION_NAME, EMBEDDING_SIZE, create_collection


class FakeClient:
    def __init__(self, exists=False):
        self.exists = exists
        self.calls = []

    def collection_exists(self, name):
        self.calls.append(("collection_exists", name))
        return self.exists

    def delete_collection(self, name):
        self.calls.append(("delete_collection", name))

    def create_collection(self, **kwargs):
        self.calls.append(("create_collection", kwargs))

    def create_payload_index(self, **kwargs):
        self.calls.append(("create_payload_index", kwargs))


def test_create_collection_and_category_payload_index():
    client = FakeClient(exists=False)

    create_collection(client)

    create_call = next(call for name, call in client.calls if name == "create_collection")
    vector_config = create_call["vectors_config"]
    assert create_call["collection_name"] == COLLECTION_NAME
    assert vector_config.size == EMBEDDING_SIZE
    assert vector_config.distance == models.Distance.COSINE
    index_call = next(call for name, call in client.calls if name == "create_payload_index")
    assert index_call["field_name"] == "category"
    assert index_call["field_schema"] == models.PayloadSchemaType.KEYWORD


def test_create_collection_recreates_existing_collection():
    client = FakeClient(exists=True)

    create_collection(client)

    names = [name for name, _ in client.calls]
    assert "delete_collection" in names
    assert "create_collection" in names
