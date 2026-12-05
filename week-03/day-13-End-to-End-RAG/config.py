"""Environment-backed application configuration."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Validated settings required by the RAG application."""

    groq_api_key: str
    groq_model: str
    embedding_model: str
    top_k: int
    similarity_threshold: float


def load_settings() -> Settings:
    """Load and validate settings from the environment and an optional .env."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError("Set GROQ_API_KEY in your environment or .env file.")

    try:
        top_k = int(os.getenv("TOP_K", "3"))
        threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))
    except ValueError as error:
        raise ValueError("TOP_K must be an integer and SIMILARITY_THRESHOLD a number.") from error
    if top_k < 1:
        raise ValueError("TOP_K must be at least 1.")
    if not -1 <= threshold <= 1:
        raise ValueError("SIMILARITY_THRESHOLD must be between -1 and 1.")

    return Settings(
        groq_api_key=api_key,
        groq_model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        top_k=top_k,
        similarity_threshold=threshold,
    )
