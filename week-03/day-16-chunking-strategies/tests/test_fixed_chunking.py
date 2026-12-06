from chunking_lab.fixed_chunking import split_fixed_size


def test_fixed_size_returns_chunks_with_configured_character_limit() -> None:
    chunks = split_fixed_size("abcdefghij", chunk_size=4)
    assert chunks == ["abcd", "efgh", "ij"]
    assert all(len(chunk) <= 4 for chunk in chunks)


def test_fixed_size_can_split_inside_words_and_returns_empty_for_empty_input() -> None:
    assert split_fixed_size("meaningful", chunk_size=5) == ["meani", "ngful"]
    assert split_fixed_size("") == []


def test_fixed_size_overlap_preserves_characters() -> None:
    chunks = split_fixed_size("abcdefgh", chunk_size=4, chunk_overlap=2)
    assert chunks == ["abcd", "cdef", "efgh"]
