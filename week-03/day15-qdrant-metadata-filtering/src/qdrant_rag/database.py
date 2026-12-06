"""Qdrant Cloud connection and collection setup."""

import logging

from qdrant_client import QdrantClient, models

from qdrant_rag.config import Settings

logger = logging.getLogger(__name__)
COLLECTION_NAME = "knowledge_filter"
EMBEDDING_SIZE = 384


def connect_to_qdrant(settings: Settings) -> QdrantClient:
    """Connect to Qdrant Cloud and verify the connection."""
    try:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        client.get_collections()
    except Exception as error:
        raise RuntimeError("Could not connect to Qdrant Cloud. Check QDRANT_URL and QDRANT_API_KEY.") from error
    return client


def create_collection(client: QdrantClient, collection_name: str = COLLECTION_NAME) -> None:
    """Recreate the lesson collection and create its category payload index."""
    try:
        if client.collection_exists(collection_name):
            logger.info("Deleting existing collection: %s", collection_name)
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=EMBEDDING_SIZE, distance=models.Distance.COSINE),
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="category",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
    except Exception as error:
        raise RuntimeError("Could not create the Qdrant collection and category payload index.") from error
    logger.info("Created collection '%s' with %s-dimensional cosine vectors.", collection_name, EMBEDDING_SIZE)
