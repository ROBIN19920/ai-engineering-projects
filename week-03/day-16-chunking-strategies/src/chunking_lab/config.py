"""Shared paths and default settings for the chunking lab."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIRECTORY = PROJECT_ROOT / "data"
OUTPUT_DIRECTORY = PROJECT_ROOT / "outputs"
INPUT_DOCUMENT_PATH = DATA_DIRECTORY / "sample_document.txt"
DEFAULT_CHUNK_SIZE = 100
FIXED_CHUNK_OVERLAP = 0
PARAGRAPH_SEPARATOR = "\n\n"
RECURSIVE_CHUNK_OVERLAP = 20
