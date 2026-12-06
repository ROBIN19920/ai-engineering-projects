from chunking_lab.comparison import calculate_statistics
from chunking_lab.recursive_chunking import split_recursively


def test_recursive_chunks_respect_size_and_empty_input() -> None:
    chunks = split_recursively("A short sentence. Another short sentence. A third sentence.", chunk_size=20, chunk_overlap=5)
    assert chunks
    assert all(len(chunk) <= 20 for chunk in chunks)
    assert split_recursively("") == []


def test_recursive_overlap_reuses_characters_between_adjacent_chunks() -> None:
    # With no larger separators available, the recursive splitter reaches its
    # character-level fallback, making the configured overlap directly visible.
    text = "abcdefghijklmnopqrstuvwxyz0123456789"
    chunks = split_recursively(text, chunk_size=10, chunk_overlap=4)
    assert len(chunks) > 1
    assert all(
        chunks[index][-4:] == chunks[index + 1][:4]
        for index in range(len(chunks) - 1)
    )


def test_statistics_match_generated_chunks() -> None:
    chunks = split_recursively("alpha beta gamma delta", chunk_size=10, chunk_overlap=2)
    stats = calculate_statistics("recursive", chunks)
    assert stats.chunk_count == len(chunks)
    assert stats.lengths == [len(chunk) for chunk in chunks]
    assert stats.minimum == min(map(len, chunks))
    assert stats.maximum == max(map(len, chunks))
