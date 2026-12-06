# Day 16 — RAG Chunking Strategies Lab

A beginner-friendly lab comparing four ways to divide text for retrieval-augmented generation (RAG). It focuses on chunk boundaries, character limits, and overlap. This is an educational comparison, not a complete RAG application: there are no embeddings, vector database, or answer-generating model.

## Why chunking matters in RAG

RAG systems retrieve document passages to give a language model useful context. Chunking controls the size and boundaries of those passages. A chunk that is too large can contain unrelated material or exceed a model's context budget; one that is too small can omit the context needed to interpret a fact. There is no universally best strategy. The right choice depends on document structure and the retrieval use case.

## Four strategies in this lab

1. **Fixed-size character chunks** use LangChain's `CharacterTextSplitter` with `separator=""`, a 100-character size, and no overlap. Because it counts characters, it can split a word or sentence in the middle.
2. **Paragraph chunks** use `CharacterTextSplitter` with `\n\n`, preserving paragraph boundaries where possible. Paragraphs that exceed 100 characters are split into character-sized pieces to keep the maximum size.
3. **Recursive character chunks** use `RecursiveCharacterTextSplitter` with its default separator hierarchy, a 100-character size, and 20 characters of overlap. It tries larger boundaries (paragraphs, then lines, then spaces) before smaller ones. Overlap is measured in **characters**, not words.
4. **Semantic topic-label demonstration** groups consecutive sample segments by explicit labels for iPhone specifications and Apple's financial information. This is a transparent conceptual illustration only. It does not infer topics, create embeddings, measure vector similarity, or call an LLM.

## Architecture and workflow

```mermaid
flowchart TD
    A[data/sample_document.txt] --> B[Load and validate]
    B --> C[Fixed character splitter]
    B --> D[Paragraph splitter]
    B --> E[Recursive character splitter]
    F[Explicitly labelled topic segments] --> G[Consecutive topic grouping]
    C --> H[Save chunk files]
    D --> H
    E --> H
    G --> H
    H --> I[Character-count comparison and examples]
```

## Project structure

```text
day-16-chunking-strategies/
├── data/sample_document.txt
├── outputs/.gitkeep
├── src/chunking_lab/
│   ├── __init__.py
│   ├── config.py
│   ├── document_loader.py
│   ├── fixed_chunking.py
│   ├── paragraph_chunking.py
│   ├── recursive_chunking.py
│   ├── semantic_chunking.py
│   ├── comparison.py
│   └── main.py
├── tests/
│   ├── test_fixed_chunking.py
│   ├── test_paragraph_chunking.py
│   └── test_recursive_chunking.py
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

`config.py` centralizes paths and defaults. `document_loader.py` validates the input. Each `*_chunking.py` module contains one strategy. `comparison.py` calculates chunk counts and character statistics. `main.py` runs strategies, saves outputs, and prints example chunks. The tests exercise chunk boundaries, size limits, overlap, and statistics.

## Technology

| Tool | Purpose |
| --- | --- |
| Python 3.11 | Application and test code |
| `langchain-text-splitters` | Character and recursive splitting implementations |
| `pytest` | Automated checks |
| `uv` | Python environment and dependency management |

## Prerequisites and setup

Install Python 3.11 and [uv](https://docs.astral.sh/uv/), then from this directory run:

```bash
uv sync
```

`uv sync` creates the environment from `pyproject.toml` and `uv.lock`.

## Run the lab

```bash
uv run python -m chunking_lab.main
```

The script reads `data/sample_document.txt`, writes each strategy's chunks under `outputs/`, prints a summary table, and shows up to two chunks per strategy. Four output files are produced: `fixed-size_chunks.txt`, `paragraph-based_chunks.txt`, `recursive_character_chunks.txt`, and `semantic_topic_labels_chunks.txt`.

## Run tests

```bash
uv run pytest
```

## Example terminal output

Counts and samples depend on the input text and splitter version. The application prints output paths and a table in this format:

```text
Saved <count> Fixed-size chunks to fixed-size_chunks.txt
Saved <count> Paragraph-based chunks to paragraph-based_chunks.txt
Saved <count> Recursive character chunks to recursive_character_chunks.txt
Saved <count> Semantic (topic labels) chunks to semantic_topic_labels_chunks.txt

Chunk comparison (character counts)
Strategy                       Chunks  Avg chars    Min    Max  Per-chunk character counts
<strategy rows populated from the current sample document>
```

The values above illustrate formatting only; run the program for actual counts.

## Understanding overlap

Overlap repeats a portion of the end of one chunk at the beginning of the next. This can keep a fact and its surrounding context available when a boundary falls between them. Recursive splitting uses 20 overlapping **characters** by default. Actual overlap can vary around separator boundaries. The fixed-size and paragraph strategies default to zero overlap.

## Strategy comparison

| Strategy | Boundary preference | Can split sentences? | Overlap | Useful observation |
| --- | --- | --- | --- | --- |
| Fixed-size | Exact character count | Yes, including within words | 0 by default | Predictable lengths, but boundaries ignore meaning |
| Paragraph-based | Blank line / paragraph | Only if a paragraph exceeds the size | 0 by default | Respects document structure when paragraphs fit |
| Recursive | Paragraph, newline, space, then smaller separators | When necessary | 20 characters | Tries to preserve larger text units before splitting smaller ones |
| Topic-label demo | Consecutive supplied labels | Between labeled topic groups | None | Shows topic separation without an automated semantic method |

## Limitations

- The sample document is small and hand-written; results do not establish a best-performing strategy.
- Character length is not token length. This lab deliberately does not implement token-based splitting.
- The topic-label example relies on labels supplied in code and is not an embedding-based or automated semantic chunker.
- There is no retrieval, vector storage, model call, or answer generation.
- Recursive overlap is a character setting; boundary-aware splitting means the exact repeated text can be affected by separator placement.

## Key learning outcomes

- Explain why RAG needs document chunks and why boundaries affect retrieved context.
- Compare character-count splitting with paragraph-aware and recursive splitting.
- Identify how overlap can preserve context across adjacent chunks.
- Distinguish a conceptual topic grouping from automated semantic chunking.
- Read character statistics while remembering that small educational examples do not prove retrieval quality.


