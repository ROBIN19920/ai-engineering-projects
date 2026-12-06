"""Environment-backed settings for the Qdrant RAG application."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Credentials and fixed lesson settings required by the application."""

    qdrant_url: str
    qdrant_api_key: str
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"


def load_settings() -> Settings:
    """Load credentials from the environment and optional project .env file."""
    load_dotenv()
    values = {
        "QDRANT_URL": os.getenv("QDRANT_URL", "").strip(),
        "QDRANT_API_KEY": os.getenv("QDRANT_API_KEY", "").strip(),
        "GROQ_API_KEY": os.getenv("GROQ_API_KEY", "").strip(),
        "GROQ_MODEL": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError(f"Set the required environment variable(s): {', '.join(missing)}.")
    return Settings(
        qdrant_url=values["QDRANT_URL"],
        qdrant_api_key=values["QDRANT_API_KEY"],
        groq_api_key=values["GROQ_API_KEY"],
        groq_model=values["GROQ_MODEL"],
    )
