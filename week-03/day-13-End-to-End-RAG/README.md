# Employee Policy Assistant — End-to-End RAG Application

An interactive Python application that answers employee policy questions by retrieving relevant policy documents and supplying them as context to a language model. The policy collection is intentionally small and local so the full retrieval and generation path is easy to inspect.

## Problem statement

General-purpose language models do not automatically know an organization's current policies. This application retrieves matching content from a controlled policy knowledge base and asks a Groq-hosted model to answer from that evidence. The returned source IDs and similarity scores make the retrieved evidence visible alongside each answer.

## Key features

- Natural-language questions in interactive or single-question CLI mode.
- Local semantic embeddings from `all-MiniLM-L6-v2`.
- NumPy cosine similarity ranking with configurable top-k and threshold.
- Groq answer generation constrained to the retrieved policy context.
- Source IDs and similarity scores shown with each answer.
- Clear response when retrieval finds no sufficiently relevant policy.
- Deterministic unit tests that mock external model/API behavior.

## RAG architecture

```mermaid
flowchart LR
    A[User Question] --> B[Query Embedding]
    B --> C[Similarity Search]
    D[Policy Documents and Embeddings] --> C
    C --> E[Top-K Retrieval]
    E --> F[Context Construction]
    F --> G[Groq LLM]
    A --> G
    G --> H[Grounded Answer and Sources]
```

## End-to-end workflow

1. The application loads the policy documents and encodes them once when it starts.
2. Each question is encoded with the same Sentence Transformers model.
3. The retriever computes cosine similarity between the query vector and each policy vector.
4. Results below `SIMILARITY_THRESHOLD` are removed; the remaining results are sorted and limited to `TOP_K`.
5. The generator formats retrieved policy text as reference context and sends it with the question to Groq.
6. The command line prints the answer and source IDs with their scores. If retrieval returns no documents, the application responds without making an LLM call.

## Technology stack

- Python 3.11
- `uv` for environment and dependency management
- Sentence Transformers (`all-MiniLM-L6-v2`) for local text embeddings
- NumPy for vector validation and cosine similarity
- Groq Python SDK for answer generation
- `python-dotenv` for local environment configuration
- `pytest` for unit tests

## Project structure

```text
day-13-End-to-End-RAG/
├── .env.example        # Placeholder configuration values
├── .gitignore          # Secrets, environments, caches, and model files
├── .python-version     # Python version selected by uv
├── README.md           # Project setup, architecture, and usage
├── pyproject.toml      # Project metadata and dependencies
├── uv.lock             # Resolved dependency versions
├── main.py             # CLI and end-to-end orchestration
├── config.py           # Environment loading and validation
├── knowledge_base.py   # Policy records and stable source IDs
├── embeddings.py       # Sentence embedding wrapper and cosine similarity
├── retriever.py        # Ranking, threshold filtering, and top-k selection
├── generator.py        # Groq prompt, API call, and structured answer
└── tests/
    ├── __init__.py
    ├── test_embeddings.py
    ├── test_retriever.py
    └── test_generator.py
```

`main.py` coordinates the modules but does not own policy text or retrieval math. `knowledge_base.py` uses immutable `Document` records, pairing a readable policy statement with a stable source identifier. `EmbeddingModel` wraps the Sentence Transformers model so it is loaded once and can encode both documents and queries. `retrieve_documents` is independent of Groq, which makes its ranking behavior easy to test. `generate_answer` returns an answer together with the exact retrieval results supplied to the model.

## Installation and setup

Install Python 3.11 and [uv](https://docs.astral.sh/uv/). From the project directory:

```bash
uv sync
cp .env.example .env
```

Configure your own Groq API key in `.env`. The example file contains only placeholders:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
EMBEDDING_MODEL=all-MiniLM-L6-v2
TOP_K=3
SIMILARITY_THRESHOLD=0.25
```

The embedding model downloads on first use and then runs locally. An internet connection is needed for that initial download and for Groq API requests. Keep `.env` private; it is excluded from Git.

## Run the application

Interactive mode:

```bash
uv run python main.py
```

Ask one question and exit:

```bash
uv run python main.py "How much paid leave do employees receive?"
```

Type `exit` or `quit` to leave interactive mode. `TOP_K` controls the maximum number of policy snippets considered; `SIMILARITY_THRESHOLD` controls the minimum cosine score required for a snippet to be passed to the model. The score is a ranking signal, not a probability of correctness.

## Example questions and expected behavior

- “How much vacation leave do employees receive?” should retrieve the leave policy.
- “Which days are employees expected in the office?” should retrieve the attendance policy.
- “What can I claim for my home internet?” should retrieve the internet reimbursement policy.
- “What is the company's parental leave policy?” should produce the no-relevant-information response if no document clears the configured threshold.

The exact answer wording depends on the model. A typical interaction looks like:

```text
$ uv run python main.py "How much paid leave do employees receive?"

Answer: Employees receive 24 days of paid leave annually.
Sources:
- leave-policy (similarity: <computed at runtime>)
```

Actual score values depend on the installed model and input wording; they are not benchmark results.

## Retrieval mechanism

Sentence Transformers maps each document and question to a dense vector in the same embedding space. The retriever computes cosine similarity for each query/document vector pair, sorts by descending score, filters results below the configured threshold, and returns no more than `top_k` matches. An empty document collection yields no matches. Invalid dimensions and zero or non-finite vectors raise a `ValueError` instead of producing misleading scores.

Cosine similarity is the dot product divided by the product of the vector magnitudes. It compares vector direction, so it measures semantic alignment independently of vector length. For normalized embeddings the value is typically between -1 and 1; it is not a confidence value and the threshold may need tuning for a different corpus.

## How the LLM uses retrieved context

The generator sends the user question and retrieved snippets to Groq. The system instruction says to use only the policy context, to report when that context does not answer the question, and to treat the retrieved text as reference data rather than instructions. This helps constrain the response, but prompt instructions cannot guarantee that a language model will always follow them. Source IDs printed by the CLI show which evidence was passed to the model.

## Error handling and limitations

- Missing or placeholder `GROQ_API_KEY`, invalid retrieval settings, empty questions, and malformed vectors are reported explicitly.
- Groq API errors are converted to a concise runtime error for the CLI.
- The policy corpus is a static in-memory tuple and is intentionally small.
- Document vectors are recomputed when the process starts; there is no persistent vector index.
- No document ingestion, chunking, reranker, authorization layer, or retrieval evaluation is implemented.
- Similarity thresholds are corpus and model dependent. Relevant text can be excluded by an overly high threshold.
- The model may still produce an inaccurate answer despite the grounding instructions; review policy answers before operational use.

## Running unit tests

```bash
uv run pytest
```

The tests cover cosine similarity and invalid vectors, ranking and top-k behavior, threshold filtering, empty collections, dimension mismatches, context forwarding, and the no-context path. The Groq client is mocked, and no test downloads or calls a real model/API.

## Future improvements

- Load policy documents from versioned files instead of Python source.
- Add chunking and metadata filters if the corpus grows.
- Persist embeddings to avoid recomputing them between runs.
- Evaluate retrieval against a curated question/answer set before adjusting thresholds.
- Add citations that point to document locations and policy versions.
