"""Tests for required environment settings."""

import pytest

from qdrant_rag.config import load_settings


def test_missing_configuration_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("qdrant_rag.config.load_dotenv", lambda: None)
    for name in ("QDRANT_URL", "QDRANT_API_KEY", "GROQ_API_KEY", "GROQ_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="QDRANT_URL, QDRANT_API_KEY, GROQ_API_KEY"):
        load_settings()
