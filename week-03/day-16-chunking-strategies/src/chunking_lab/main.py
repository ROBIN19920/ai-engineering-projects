"""Run all four chunking demonstrations and write their output files."""

from pathlib import Path

from chunking_lab.comparison import format_comparison
from chunking_lab.config import OUTPUT_DIRECTORY
from chunking_lab.document_loader import load_document
from chunking_lab.fixed_chunking import split_fixed_size
from chunking_lab.paragraph_chunking import split_by_paragraph
from chunking_lab.recursive_chunking import split_recursively
from chunking_lab.semantic_chunking import LIMITATION, SAMPLE_SEGMENTS, group_by_topic


def save_chunks(path: Path, chunks: list[str]) -> None:
    """Write numbered chunks to a UTF-8 text file."""
    body = "\n\n".join(f"--- Chunk {index} ({len(chunk)} characters) ---\n{chunk}" for index, chunk in enumerate(chunks, start=1))
    path.write_text(body + "\n", encoding="utf-8")


def main() -> None:
    """Run the learning lab from document loading through comparison."""
    document = load_document()
    results = {
        "Fixed-size": split_fixed_size(document),
        "Paragraph-based": split_by_paragraph(document),
        "Recursive character": split_recursively(document),
        "Semantic (topic labels)": group_by_topic(SAMPLE_SEGMENTS),
    }
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for name, chunks in results.items():
        filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + "_chunks.txt"
        output_path = OUTPUT_DIRECTORY / filename
        save_chunks(output_path, chunks)
        print(f"Saved {len(chunks)} {name} chunks to {output_path.name}")

    print("\nChunk comparison (character counts)")
    print(format_comparison(results))
    print(f"\n{LIMITATION}")
    print("\nExample chunks")
    for name, chunks in results.items():
        print(f"\n[{name}]")
        for index, chunk in enumerate(chunks[:2], start=1):
            print(f"Chunk {index}: {chunk}")


if __name__ == "__main__":
    main()
