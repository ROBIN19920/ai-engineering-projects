"""Recursive character splitting with LangChain's default separator order."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from chunking_lab.config import DEFAULT_CHUNK_SIZE, RECURSIVE_CHUNK_OVERLAP


def split_recursively(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = RECURSIVE_CHUNK_OVERLAP,
) -> list[str]:
    """Split using default paragraph, newline, space, then character separators."""
    if not text:
        return []
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)
