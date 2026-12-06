import pytest

from qdrant_rag.config import load_settings


def test_load_settings_reads_environment(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example")
    monkeypatch.setenv("QDRANT_API_KEY", "qdrant-test")
    monkeypatch.setenv("GROQ_API_KEY", "groq-test")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    settings = load_settings()

    assert settings.qdrant_url == "https://qdrant.example"
    assert settings.qdrant_api_key == "qdrant-test"
    assert settings.groq_api_key == "groq-test"
    assert settings.groq_model == "openai/gpt-oss-120b"


def test_load_settings_reports_missing_variables(monkeypatch):
    for name in ("QDRANT_URL", "QDRANT_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError, match="QDRANT_URL"):
        load_settings()
