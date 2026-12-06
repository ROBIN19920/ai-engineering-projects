"""Load and validate the lab's sample document."""

from pathlib import Path

from chunking_lab.config import INPUT_DOCUMENT_PATH


def load_document(path: Path = INPUT_DOCUMENT_PATH) -> str:
    """Read a UTF-8 text document, reporting missing or empty input clearly."""
    if not path.exists():
        raise FileNotFoundError(f"Sample document was not found: {path}")
    if not path.is_file():
        raise OSError(f"Document path is not a file: {path}")

    document = path.read_text(encoding="utf-8")
    if not document.strip():
        raise ValueError(f"Sample document is empty: {path}")
    return document
