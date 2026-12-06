"""Paragraph-aware splitting with a size fallback for oversized paragraphs."""

from langchain_text_splitters import CharacterTextSplitter

from chunking_lab.config import DEFAULT_CHUNK_SIZE, FIXED_CHUNK_OVERLAP, PARAGRAPH_SEPARATOR


def split_by_paragraph(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = FIXED_CHUNK_OVERLAP,
) -> list[str]:
    """Keep paragraphs together where possible and split any oversized one."""
    if not text:
        return []
    if chunk_size <= 0 or not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller")

    paragraphs = [part.strip() for part in text.split(PARAGRAPH_SEPARATOR) if part.strip()]
    paragraph_splitter = CharacterTextSplitter(
        separator=PARAGRAPH_SEPARATOR,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        strip_whitespace=True,
    )
    fallback_splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        strip_whitespace=False,
    )

    chunks: list[str] = []
    current_paragraphs: list[str] = []
    current_length = 0

    def flush() -> None:
        if current_paragraphs:
            joined = PARAGRAPH_SEPARATOR.join(current_paragraphs)
            chunks.extend(paragraph_splitter.split_text(joined))
            current_paragraphs.clear()

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            flush()
            chunks.extend(fallback_splitter.split_text(paragraph))
            continue

        added_length = len(paragraph) + (len(PARAGRAPH_SEPARATOR) if current_paragraphs else 0)
        if current_paragraphs and current_length + added_length > chunk_size:
            flush()
            current_length = 0
            added_length = len(paragraph)
        current_paragraphs.append(paragraph)
        current_length += added_length

    flush()
    return chunks
