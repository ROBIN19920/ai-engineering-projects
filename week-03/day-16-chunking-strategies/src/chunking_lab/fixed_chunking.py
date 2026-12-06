"""Fixed character-count splitting."""

from langchain_text_splitters import CharacterTextSplitter

from chunking_lab.config import DEFAULT_CHUNK_SIZE, FIXED_CHUNK_OVERLAP


def split_fixed_size(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = FIXED_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into character-sized pieces, even within words or sentences."""
    if not text:
        return []
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller")
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        strip_whitespace=False,
    )
    return splitter.split_text(text)
