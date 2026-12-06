# Day 15 — Qdrant RAG with Metadata Filtering

A focused implementation of the Day 15 lesson: store employee-policy embeddings and their metadata in Qdrant Cloud, retrieve semantically similar records, optionally constrain retrieval by category, and pass the retrieved context to Groq for an answer.

> **Learning scope:** This project follows the concepts and tools in the trainer's Day 15 repository and video. The implementation is organized for readability and reproducibility; it does not introduce additional retrieval frameworks or new AI components.

## Project overview

The knowledge base contains six employee-policy records. Each record has three fields: `text`, `category`, and `is_active`. The text is converted into a 384-dimensional embedding with `all-MiniLM-L6-v2`. Qdrant stores the vector together with the original fields as a point payload.

At query time, the question is embedded using the same model. Qdrant returns the three most similar vectors using cosine similarity. The same search can also be restricted with a payload filter, such as `category = reimbursement`. The retrieved text becomes the context supplied to the Groq model.

## What this project demonstrates

- Loading structured knowledge records from `knowledge.json`.
- Generating document and query embeddings with Sentence Transformers.
- Creating a Qdrant collection with 384-dimensional vectors and cosine distance.
- Storing each document's metadata in the Qdrant payload.
- Creating a keyword payload index on the `category` field.
- Uploading vectors and payloads with Qdrant `upsert`.
- Performing top-K semantic search.
- Applying an exact-match category filter using `Filter`, `FieldCondition`, and `MatchValue`.
- Supplying retrieved context to Groq for a context-grounded response.

## Technology stack

| Technology | Role in the project |
| --- | --- |
| Python 3.11 | Application implementation |
| Qdrant Cloud / `qdrant-client` | Vector storage, similarity search, and payload filtering |
| Sentence Transformers | Text embeddings using `all-MiniLM-L6-v2` |
| Groq | LLM response generation |
| `python-dotenv` | Environment variable loading |
| `uv` | Dependency and environment management |

## Architecture

```mermaid
flowchart TD
    A[knowledge.json] --> B[Read text and metadata]
    B --> C[Sentence Transformers\nall-MiniLM-L6-v2]
    C --> D[384-dimensional embeddings]
    B --> E[Qdrant point payload\ntext, category, is_active]
    D --> F[Qdrant PointStruct]
    E --> F
    F --> G[Qdrant Cloud collection\nCOSINE distance]
    G --> H[Category payload index]

    I[User question] --> J[Question embedding]
    J --> K[Qdrant query_points]
    G --> K
    L[Optional category filter] --> K
    K --> M[Top 3 matching records]
    M --> N[Retrieved text context]
    I --> O[Groq LLM]
    N --> O
    O --> P[Final answer]
```

## How the pipeline works

### 1. Load the knowledge base

`data/knowledge.json` contains six records. The original text and metadata are retained together. The metadata fields used in the lesson are:

| Field | Example | Purpose |
| --- | --- | --- |
| `text` | `Employees receive 24 days of paid leave per year.` | Text to embed and retrieve |
| `category` | `leave` | Category used by the payload filter |
| `is_active` | `true` | Additional metadata stored in the payload |

### 2. Connect to Qdrant Cloud and create a collection

The application connects with `QDRANT_URL` and `QDRANT_API_KEY`. It creates the `knowledge_filter` collection with 384-dimensional vectors and cosine distance. As in the trainer's script, an existing collection with this name is deleted and recreated when the setup runs.

### 3. Create embeddings

The `all-MiniLM-L6-v2` Sentence Transformers model converts every knowledge record's `text` into a 384-dimensional vector. The same model is used to encode the user's question so that both documents and questions are represented in the same vector space.

### 4. Store points and metadata

Each Qdrant point contains:

- An integer point ID.
- The document embedding.
- The original JSON object as its payload (`text`, `category`, and `is_active`).

The project creates a keyword payload index for `category`. This makes the category field available for the category-based filtering demonstrated in the lesson.

### 5. Semantic search

The question embedding is sent to Qdrant through `query_points`. With `top_k=3`, Qdrant returns up to three nearest records and their similarity scores.

### 6. Semantic search with a metadata filter

The filter uses an exact match on the payload field `category`:

```python
query_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="reimbursement")
        )
    ]
)
```

Qdrant applies this condition while searching. The result must satisfy the category condition as well as rank as a semantic match. This is different from retrieving unrestricted nearest neighbors and filtering the returned list afterward.

### 7. Generate an answer with Groq

The retrieved text is joined into a context string and passed to the Groq chat completion request. The prompt instructs the model to answer only from the supplied context and to return `I don't know based on the provided information.` when the answer is absent.

## Repository structure

```text
day-15-Qdrant-RAG-Metadata-Filtering/
├── .env.example
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── data/
│   └── knowledge.json
├── src/
│   └── qdrant_rag/
│       ├── __init__.py
│       ├── config.py       # Environment variables and settings
│       ├── database.py     # Qdrant Cloud and collection setup
│       ├── embeddings.py   # Sentence Transformers embeddings
│       ├── retrieval.py    # Ingestion, semantic search, payload filters
│       ├── generator.py    # Groq answer generation
│       └── main.py         # End-to-end execution
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_retrieval.py
    └── test_generator.py
```

## Prerequisites

- Python 3.11
- [`uv`](https://docs.astral.sh/uv/)
- A Qdrant Cloud cluster, URL, and API key
- A Groq API key
- Internet access for downloading the embedding model and calling the services

## Setup

### 1. Clone the repository and enter the project directory

```bash
git clone https://github.com/ROBIN19920/ai-engineering-projects.git
cd ai-engineering-projects/week-03/day-15-Qdrant-RAG-Metadata-Filtering
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Add your own credentials to `.env`:

```env
QDRANT_URL=https://your-qdrant-cluster-url
QDRANT_API_KEY=your_qdrant_api_key
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Never commit `.env` or expose API keys in source files.

## Run the project

### Unfiltered semantic search

```bash
uv run python -m qdrant_rag.main "How many vacation days do I get?"
```

### Semantic search with a category filter

```bash
uv run python -m qdrant_rag.main "How much can I claim for home internet?" --category reimbursement
```

The `--category` argument demonstrates the category payload filter from the lesson. Supported category values in the supplied knowledge base are `leave`, `workplace`, `reimbursement`, and `career`.

> **Important:** The setup recreates the `knowledge_filter` collection on each run, matching the trainer's demonstration. Do not point this example at a collection containing data you need to keep.

## Example queries

| Query | Filter | Relevant knowledge category |
| --- | --- | --- |
| How many vacation days do I get? | None | `leave` |
| How much can I claim for home internet? | `reimbursement` | `reimbursement` |
| What is the gym reimbursement amount? | `reimbursement` | `reimbursement` |
| Which days are employees expected in the office? | None | `workplace` |
| What is the notice period? | `career` | `career` |

## Key learning outcomes

After completing this project, you should be able to explain:

1. How a knowledge record is represented as an embedding and a Qdrant point.
2. Why the original metadata is stored in the point payload alongside the vector.
3. How a payload index is created for the `category` field.
4. How semantic retrieval differs from semantic retrieval constrained by a metadata filter.
5. How the retrieved text is used as context for the Groq LLM.

## Scope and boundaries

This implementation stays with the concepts demonstrated in Day 15: JSON knowledge records, Sentence Transformers embeddings, Qdrant Cloud collections, cosine similarity, payload metadata and indexing, semantic search, category filtering, and Groq response generation. It does not add a web UI, API server, agent framework, additional vector database, reranker, hybrid search, or a new retrieval strategy.

