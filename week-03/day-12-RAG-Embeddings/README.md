# Day 12 — Text Embeddings and Semantic Search

This project introduces text embeddings and uses them for a small semantic search experiment. A pretrained Sentence Transformers model turns sentences and documents into numeric vectors; NumPy cosine similarity compares those vectors. This is a focused retrieval lesson, not a complete RAG chatbot.

## Concepts learned

- **Text embeddings:** dense numeric vectors representing text. Similar meanings often map to vectors pointing in similar directions, even when words differ.
- **Sentence Transformers:** a library for using pretrained models to encode sentences and paragraphs. `all-MiniLM-L6-v2` produces 384-dimensional embeddings and runs locally after its model files are available.
- **Vector representations:** each text becomes an array of numbers. The model's output for a document and a query can be compared because both use the same model and vector space.
- **Cosine similarity:** the dot product divided by the product of vector magnitudes. Values closer to 1 indicate more aligned directions. It is a ranking signal, not a calibrated probability or a guarantee of relevance.
- **Semantic search:** encode a query and each document, score every pair, and sort documents by descending score.

## Project architecture

```text
day-12-RAG-Embeddings/
├── .env                # Local configuration; currently contains no required values
├── .env.example        # Safe configuration template; no API key is needed
├── .gitignore          # Ignores local secrets, environments, and generated caches
├── .python-version     # Selects Python 3.11 with uv
├── README.md           # Learning notes and setup guide
├── main.py             # Command-line entry point for the two experiments
├── embed_rag.py        # Sentence embeddings and a NumPy cosine comparison
├── semantic_search.py  # Sample document corpus and similarity ranking
├── pyproject.toml      # Project metadata and direct dependencies
└── uv.lock             # Reproducible resolved dependency versions
```

`main.py` accepts one argument and imports only the selected experiment. `embed_rag.py` encodes two related example sentences, displays the vector sizes and first ten values, then compares the vectors. `semantic_search.py` encodes a fixed collection and query, calculates one cosine score per document, and prints the three highest-ranked results. Both experiment modules validate text/vector inputs before calculating similarity.

## Prerequisites

- Python 3.11
- [uv](https://docs.astral.sh/uv/) for environment and dependency management
- Internet access for installing packages and downloading `all-MiniLM-L6-v2` on its first run

No API key or cloud model account is required. Sentence Transformers downloads the pretrained model and runs inference locally. No `.env` variable is currently read by the application.

## Clone and install

From the parent directory where you want the repository:

```bash
git clone https://github.com/ROBIN19920/ai-engineering-projects.git
cd ai-engineering-projects/week-03/day-12-RAG-Embeddings
uv sync
```

If you are working in a copy of the repository that already includes this project, simply `cd` into `week-03/day-12-RAG-Embeddings` and run `uv sync` there. `uv sync` reads `pyproject.toml` and `uv.lock`, creates the local `.venv/`, and installs the locked dependencies.

## Environment setup

The project currently needs no environment variables. `.env.example` documents this and can be copied to create your ignored local `.env` file if you want one:

```bash
cp .env.example .env
```

Do not add credentials: no API key is required. `.env` is excluded from Git; `.env.example` is intentionally trackable.

## Run the experiments

Run the embedding comparison:

```bash
uv run main.py embeddings
```

Run semantic search over the built-in sample documents:

```bash
uv run main.py search
```

The equivalent direct script commands are `uv run embed_rag.py` and `uv run semantic_search.py`. The first experiment run may download model files; subsequent runs generally use the local model cache.

## Similarity in plain language

An embedding is a point represented by many coordinates. Cosine similarity compares the angle between two vectors rather than their lengths. This is useful for comparing text vectors: a query like “find text that means the same thing” can rank a document about semantic search highly even when they do not share many exact words. The program sorts every document score from highest to lowest and shows the first three.

## Troubleshooting and reproducing results

- **Package installation fails:** check that Python 3.11 and `uv` are available, then retry `uv sync` with an internet connection. The lockfile records resolved dependency versions for repeatable installs.
- **Model download fails:** confirm internet access and available disk space. The first run downloads `all-MiniLM-L6-v2`; inference then runs locally.
- **A cached model is unavailable:** run either experiment again while online so Sentence Transformers can fetch the model. The cache is normally outside this project; if you place generated model files inside it, `.gitignore` excludes `.cache/`, `models/`, and `huggingface/`.
- **Reproduce an environment:** clone the repository, enter this project directory, and run `uv sync`; then run each command above. `uv.lock` pins the resolved dependency graph, while `.python-version` selects Python 3.11.

## Limitations

- The sample corpus is tiny, fixed in the source code, and not loaded from real files.
- Every document is embedded in memory for each run; there is no persistent index or vector database.
- Similarity scores are approximate relevance signals and require human judgment.
- Model quality depends on the language, domain, and intended use; this model is not guaranteed to fit every task.
- Long documents may need to be split into smaller passages before embedding. Chunking, indexing, evaluation, and answer generation are outside this exercise.
- The first model download needs network access and disk space.

## Learning-source reference and differences

- Lecture: [Padho with Pratyush — Day 12](https://www.youtube.com/watch?v=fqf4pdGCev0)
- Reference implementation: [week3/day12 on GitHub](https://github.com/perryvegehan/padho_with_pratyush_Ai_Enginner/tree/main/week3/day12)

The reference folder contains `embed_rag.py`, `main.py`, and project metadata. This implementation keeps the embedding demonstration and its Sentence Transformers/NumPy approach, adds more input checks and explanations, and adds the requested standalone `semantic_search.py` document-ranking experiment. It does not add a chatbot, external LLM API, or vector database.
