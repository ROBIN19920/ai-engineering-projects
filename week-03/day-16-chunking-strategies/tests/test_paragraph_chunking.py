from chunking_lab.paragraph_chunking import split_by_paragraph


def test_short_paragraphs_are_preserved_as_chunks() -> None:
    chunks = split_by_paragraph("First paragraph.\n\nSecond paragraph.", chunk_size=30)
    assert chunks == ["First paragraph.", "Second paragraph."]


def test_paragraphs_fit_together_when_the_combined_text_fits() -> None:
    chunks = split_by_paragraph("One.\n\nTwo.", chunk_size=20)
    assert chunks == ["One.\n\nTwo."]


def test_oversized_paragraph_is_split_and_size_is_respected() -> None:
    chunks = split_by_paragraph("abcdefghij", chunk_size=4)
    assert chunks == ["abcd", "efgh", "ij"]
    assert all(len(chunk) <= 4 for chunk in chunks)


def test_empty_input_returns_no_chunks() -> None:
    assert split_by_paragraph("") == []
