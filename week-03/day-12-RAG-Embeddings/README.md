

# Text Embeddings and Semantic Search

A lightweight Python project that converts text into dense vector representations and ranks documents by semantic similarity. It uses a pretrained Sentence Transformers model to generate embeddings and NumPy to calculate cosine similarity.

## Overview

The project contains two runnable components:

- **Embedding comparison** — encodes two text inputs and compares their vector representations using cosine similarity.
- **Semantic search** — encodes a query and a small in-memory document collection, scores each document against the query, and returns the highest-ranked matches.

The embedding model, `all-MiniLM-L6-v2`, produces 384-dimensional sentence embeddings and runs locally.

## Technical Stack

- Python 3.11
- Sentence Transformers
- NumPy
- uv for dependency and environment management

## Project Structure

```text
day-12-RAG-Embeddings/
├── embed_rag.py        # Embedding generation and cosine similarity
├── main.py             # Command-line entry point
├── semantic_search.py  # Similarity-based document retrieval
├── pyproject.toml      # Project metadata and dependencies
├── uv.lock             # Locked dependency versions
└── README.md
```

## Setup

Install [uv](https://docs.astral.sh/uv/) if it is not already available.

From the repository root:

```bash
cd week-03/day-12-RAG-Embeddings
uv sync
```

This creates the project environment and installs the dependencies recorded in the lockfile. Python 3.11 is selected through `.python-version`.

The pretrained model is downloaded automatically on the first run. An internet connection is required for the initial download; model inference runs locally afterward.

## Usage

Run the embedding comparison:

```bash
uv run main.py embeddings
```

Run semantic search against the included sample document collection:

```bash
uv run main.py search
```

The components can also be run independently:

```bash
uv run embed_rag.py
uv run semantic_search.py
```

## How It Works

1. The Sentence Transformers model converts each input text into a 384-dimensional vector.
2. The query and document vectors are represented in the same embedding space.
3. Cosine similarity measures the alignment between the query vector and each document vector.
4. Documents are sorted by similarity score, with the highest-scoring matches returned first.

Cosine similarity is a ranking signal, not a probability or a guarantee that a result is relevant.

## Scope and Limitations

- The document collection is a small sample defined in code.
- Documents and embeddings are held in memory; no persistent index or vector database is used.
- Retrieval is based on cosine similarity and does not include a reranking stage.
- The project does not generate answers or implement a complete retrieval-augmented generation (RAG) pipeline.
- Model performance depends on the language and domain of the input text.
- Production use would require additional work such as document ingestion, chunking, persistent indexing, retrieval evaluation, and monitoring.

## Reproducibility

The project uses `pyproject.toml` for dependency declarations and `uv.lock` to record resolved package versions. To recreate the environment, run:

```bash
uv sync
```

