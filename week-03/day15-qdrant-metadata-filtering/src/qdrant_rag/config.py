"""Environment-backed configuration for Qdrant Cloud and Groq."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    qdrant_url: str
    qdrant_api_key: str
    groq_api_key: str
    groq_model: str = "openai/gpt-oss-120b"


def load_settings() -> Settings:
    """Load required credentials from environment variables or .env."""
    load_dotenv()
    values = {
        "QDRANT_URL": os.getenv("QDRANT_URL", "").strip(),
        "QDRANT_API_KEY": os.getenv("QDRANT_API_KEY", "").strip(),
        "GROQ_API_KEY": os.getenv("GROQ_API_KEY", "").strip(),
        "GROQ_MODEL": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
    }
    missing = [key for key, value in values.items() if not value]
    if missing:
        raise ValueError(f"Set the required environment variable(s): {', '.join(missing)}.")
    return Settings(
        qdrant_url=values["QDRANT_URL"],
        qdrant_api_key=values["QDRANT_API_KEY"],
        groq_api_key=values["GROQ_API_KEY"],
        groq_model=values["GROQ_MODEL"],
    )
