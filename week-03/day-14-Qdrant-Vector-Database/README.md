# Day 14 — Qdrant Vector Database and RAG Pipeline

A small employee-policy question-answering application that stores Sentence Transformers vectors in Qdrant Cloud, retrieves the three closest policy lines, and sends those lines to Groq as context for an answer.

## Objective

Learn how a vector database stores embeddings and supports semantic search, then connect the retrieved text to a context-grounded language-model response.

## Problem statement

Keyword search can miss policy statements when a question uses different wording from the source. This project encodes each policy line and the user's question into vectors, asks Qdrant Cloud for the most similar lines, and supplies those results to a Groq model. The model is instructed to answer only from the retrieved context.

## Technologies

| Technology | Use |
| --- | --- |
| Python 3.11 and `uv` | Application and dependency management |
| Qdrant Client and Qdrant Cloud | Persistent vector collection and semantic search |
| Sentence Transformers `all-MiniLM-L6-v2` | Local text embedding model; 384 values per vector |
| Groq API, `openai/gpt-oss-120b` | Context-grounded answer generation |
| `python-dotenv` | Load credentials from `.env` |
| `pytest` | Unit tests with external services mocked |

## Features

- Loads the six employee-policy statements from `data/knowledge.txt`.
- Creates the Qdrant collection when missing and checks an existing collection for compatible vector settings.
- Embeds the policy lines and upserts them using stable integer point IDs.
- Retrieves the top three matches and displays their text and similarity scores.
- Sends retrieved text and the question to Groq; an empty context returns the fixed “I don't know” response without an API call.
- Keeps Qdrant and Groq credentials in environment variables.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion[Knowledge ingestion]
        A[data/knowledge.txt] --> B[Sentence Transformers document embeddings\n384 dimensions]
        B --> C[Qdrant PointStruct objects\ninteger IDs and text payload]
        C --> D[Qdrant Cloud collection\nCOSINE distance]
        A --> C
    end

    subgraph QA[Question answering]
        E[User question] --> F[Sentence Transformers query embedding]
        F --> G[Qdrant cosine similarity search]
        D --> G
        G --> H[Top 3 results and scores]
        H --> I[Retrieved context]
        E --> J[Groq LLM]
        I --> J
        J --> K[Final answer]
    end
```

## End-to-end workflow

1. `config.py` loads and validates the Qdrant URL, Qdrant API key, and Groq API key.
2. `database.py` connects to Qdrant Cloud, creates the collection if it is missing, or checks that the existing collection has one unnamed 384-dimensional cosine vector.
3. `embeddings.py` loads `all-MiniLM-L6-v2` once. The same model encodes policy lines and user questions.
4. `retrieval.py` reads non-empty lines from `data/knowledge.txt`, constructs points whose payload contains the original text, and upserts them. IDs start at 1 and follow file order, so reruns update the same points.
5. Qdrant compares the query embedding with stored vectors and returns at most three results with scores.
6. Retrieved text is joined into context. `generator.py` asks Groq to answer only from that context and specifies the fallback response for absent information.
7. `main.py` displays retrieved lines and scores, followed by the answer.

## How Qdrant is used

The application connects directly to **Qdrant Cloud** using its URL and API key. It uses a collection named `knowledge`, matching the lesson. Each point contains a 384-dimensional vector and a payload with a `text` field. The collection uses cosine distance. The application does not remove or recreate an existing collection; it reuses it only if its vector configuration is compatible.

### Embeddings and cosine similarity

An embedding represents text as a numeric vector. Sentence Transformers generates vectors for both stored policy statements and questions using `all-MiniLM-L6-v2`. Qdrant's cosine distance compares the directions of vectors, allowing differently worded but semantically related text to rank near one another. A score is a similarity measure, not a probability that the result is correct.

### Upsert and top-K retrieval

Qdrant `upsert` inserts a point or replaces the point with the same ID. Stable integer IDs make repeated ingestion idempotent for this fixed file and avoid deleting the collection. At question time, the query embedding is searched with `limit=3`; these are the top-K results where K defaults to 3.

### Context-grounded generation

The retrieved policy text is passed to Groq along with the user question. The prompt directs the model to use only the supplied context and to say “I don't know based on the provided information.” when that context is insufficient. Prompt instructions guide model behavior but cannot guarantee correctness.

## Project structure

```text
day-14-Qdrant-Vector-Database/
├── .env.example
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
├── data/
│   └── knowledge.txt
├── src/
│   └── qdrant_rag/
│       ├── __init__.py
│       ├── config.py       # Environment loading and validation
│       ├── database.py     # Qdrant connection and collection validation
│       ├── embeddings.py   # Reusable document and query embeddings
│       ├── retrieval.py    # File loading, upsert, search, and context
│       ├── generator.py    # Groq prompt and response generation
│       └── main.py         # End-to-end orchestration and CLI
└── tests/
    ├── __init__.py
    ├── test_config.py
    ├── test_database.py
    ├── test_embeddings.py
    ├── test_retrieval.py
    └── test_generator.py
```

## Prerequisites

- Python 3.11
- [`uv`](https://docs.astral.sh/uv/)
- A Qdrant Cloud cluster and API key
- A Groq API key
- Network access to download the embedding model on first run and reach both APIs

## Qdrant Cloud setup

Create a Qdrant Cloud cluster, then copy its cluster URL and API key from the cluster's connection details. This application creates its `knowledge` collection the first time it runs.

## Groq API setup

Create a Groq API key in your Groq account. The model used by the application is `openai/gpt-oss-120b`.

## Environment variables

From this project directory, create a local `.env` file:

```bash
cp .env.example .env
```

Then set the values without quotes unless your shell requires them:

```env
QDRANT_URL=https://your-cluster-url
QDRANT_API_KEY=your_qdrant_api_key
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-120b`. `.env` is excluded from Git. Never commit API keys.

## Installation

From `week-03/day-14-Qdrant-Vector-Database/`:

```bash
uv sync
```

`uv sync` installs the project dependencies and creates the local `.venv` environment from `uv.lock`.

## Run the project

Run with the default question:

```bash
uv run python -m qdrant_rag.main
```

Or provide a question:

```bash
uv run python -m qdrant_rag.main "How much can I claim for home internet?"
```

The first run downloads the embedding model, checks or creates the Qdrant collection, upserts the knowledge file, searches for the question, and calls Groq when results provide context.

## Example questions and expected behavior

- “How many days of paid leave do employees receive?” should retrieve the 24-day leave statement.
- “Which days do employees work from the office?” should retrieve the office schedule.
- “What is the home internet reimbursement?” should retrieve the Rs 2000 monthly reimbursement statement.
- “What is the parental leave policy?” may retrieve unrelated nearest neighbors; the language model is instructed to return the fallback when the retrieved context does not answer it.

Example output shape (scores and wording are computed at runtime and are not asserted here):

```text
Retrieved documents:
- Employees can claim Rs 2000 per month for home internet. (similarity: <runtime score>)
- ... (similarity: <runtime score>)

Answer: <answer generated by Groq from the retrieved context>
```

Similarity values depend on the model and query. No benchmark score is claimed.

## Limitations

- The example indexes a small, static text file with one policy statement per line.
- It does not split long documents, filter by metadata, or use hybrid or advanced retrieval.
- Retrieval always requests the top three points and does not apply a similarity threshold.
- Groq receives only the text returned from Qdrant; incomplete or unrelated retrieval can limit the answer.
- The prompt encourages grounded answers but cannot guarantee that the model will always follow the instruction.
- The application requires Qdrant Cloud and Groq credentials for the full workflow; unit tests mock those services.

## Key learning outcomes

- How Sentence Transformers converts text into fixed-size vectors.
- How Qdrant stores vectors with payloads and searches by cosine similarity.
- How stable point IDs and `upsert` support repeatable ingestion.
- How top-K retrieval provides context to a language model.
- How environment variables keep service credentials out of source code.

## Difference from Day 13

Day 13 computes cosine similarity in application memory and keeps the policy records in Python. Day 14 stores vectors in Qdrant Cloud and asks the database to perform similarity search. This project follows Day 13's Python 3.11, `uv`, pytest, and environment-based configuration conventions while using the requested `src/qdrant_rag` package layout.

## References

- [Day 14 lesson repository](https://github.com/perryvegehan/padho_with_pratyush_Ai_Enginner/tree/main/week3/day14)
- [Day 14 video lesson](https://www.youtube.com/watch?v=7bxSYeNSWmQ)
- [Day 13 project in this repository](../day-13-End-to-End-RAG/README.md)
- [Qdrant documentation](https://qdrant.tech/documentation/)
- [Sentence Transformers documentation](https://www.sbert.net/)
- [Groq API documentation](https://console.groq.com/docs/quickstart)
