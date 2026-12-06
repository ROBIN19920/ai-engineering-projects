"""Qdrant Cloud connection and compatible collection management."""

import logging

from qdrant_client import QdrantClient
from qdrant_client.http import models

from qdrant_rag.config import Settings

logger = logging.getLogger(__name__)

VECTOR_SIZE = 384
COLLECTION_NAME = "knowledge"


def connect_to_qdrant(settings: Settings) -> QdrantClient:
    """Create and verify a Qdrant Cloud connection without exposing credentials."""
    try:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
        client.get_collections()
    except Exception as error:
        raise RuntimeError("Could not connect to Qdrant Cloud. Check the URL and credentials.") from error
    return client


def ensure_collection(
    client: QdrantClient, collection_name: str = COLLECTION_NAME
) -> None:
    """Create the cosine collection, or verify an existing collection is compatible."""
    try:
        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
            )
            logger.info("Created Qdrant collection '%s'.", collection_name)
            return
        collection = client.get_collection(collection_name)
    except Exception as error:
        raise RuntimeError("Could not inspect or create the Qdrant collection.") from error

    vector_config = collection.config.params.vectors
    if isinstance(vector_config, dict):
        raise ValueError(
            f"Collection '{collection_name}' uses named vectors; expected one unnamed 384-dimensional cosine vector."
        )
    if vector_config.size != VECTOR_SIZE or vector_config.distance != models.Distance.COSINE:
        raise ValueError(
            f"Collection '{collection_name}' is incompatible: expected vector size {VECTOR_SIZE} and cosine distance."
        )
