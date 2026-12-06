# AI Engineering Projects

A hands-on portfolio documenting practical exercises in **Large Language Models (LLMs), prompt engineering, embeddings, semantic search, Retrieval-Augmented Generation (RAG), vector databases, metadata filtering, and document chunking**.

The repository is organized into independent, day-wise projects. Each project has its own implementation, dependencies, and README so that its design, setup, and limitations can be explored separately.

> **Scope and accuracy:** This overview reflects the project directories and source documentation present in this repository. These are learning projects and focused technical exercises; they are not presented as production deployments or benchmark results.

---

## Learning Roadmap

```mermaid
flowchart TD
    A[Day 01 · LLM API Integration] --> B[Day 02 · System Prompts and Temperature]
    B --> C[Day 03 · Token Usage]
    C --> D[Day 06 · Prompt Engineering and Classification]
    D --> E[Day 11 · RAG Fundamentals]
    E --> F[Day 12 · Text Embeddings and Semantic Search]
    F --> G[Day 13 · End-to-End RAG]
    G --> H[Day 14 · Qdrant Vector Database]
    H --> I[Day 15 · Metadata Filtering]
    I --> J[Day 16 · Chunking Strategies]
```

## Project Index

| Week | Day | Project | Main concepts |
|---|---:|---|---|
| Week 01 | 01 | [First LLM API Integration](week-01/day-01-llm-api/) | Groq API, chat completions, API credentials |
| Week 01 | 02 | [System Roles and Temperature](week-01/day-02-system-role_Temp/) | Chat roles, system prompts, temperature experiments |
| Week 01 | 03 | [Token Usage in LLMs](week-01/day-03-token-usage/) | Prompt, completion, and total token usage |
| Week 02 | 06 | [Prompt Engineering — Complaint Classification](week2/day6/) | Prompt structure, few-shot examples, output validation |
| Week 03 | 11 | [Introduction to RAG](week-03/day-11-RAG-intro/) | Keyword retrieval and context-grounded generation |
| Week 03 | 12 | [Text Embeddings and Semantic Search](week-03/day-12-RAG-Embeddings/) | Sentence embeddings and cosine similarity |
| Week 03 | 13 | [End-to-End RAG — Employee Policy Assistant](week-03/day-13-End-to-End-RAG/) | In-memory semantic retrieval and LLM generation |
| Week 03 | 14 | [Qdrant Vector Database and RAG](week-03/day-14-Qdrant-Vector-Database/) | Vector storage, upsert, top-K search |
| Week 03 | 15 | [Qdrant RAG with Metadata Filtering](week-03/day15-qdrant-metadata-filtering/) | Payload metadata and category-filtered retrieval |
| Week 03 | 16 | [RAG Chunking Strategies Lab](week-03/day-16-chunking-strategies/) | Fixed, paragraph, recursive, and topic-label chunking |

---

# Projects in Detail

## Week 01 — LLM Fundamentals

### Day 01 — First LLM API Integration

[Project directory](week-01/day-01-llm-api/) · [Project README](week-01/day-01-llm-api/README.md)

A Python application that sends a user prompt to a hosted language model through the Groq chat-completions API and displays the generated response.

**Implementation and concepts**
- Load the Groq API key from a local environment file.
- Initialize the Groq Python SDK client and select a model.
- Construct a chat-completion request with a user message.
- Read and print the assistant response from the API result.

**Technology:** Python, Groq API, Groq Python SDK, `python-dotenv`, `uv`.

### Day 02 — System Roles and Temperature

[Project directory](week-01/day-02-system-role_Temp/) · [Project README](week-01/day-02-system-role_Temp/README.md)

A collection of experiments exploring how message roles, system instructions, and temperature influence generated responses. The experiments compare outputs while holding other request settings constant where appropriate.

**Implementation and concepts**
- Use system and user messages in a chat-completion request.
- Compare different system instructions: concise explainer, patient tutor, and technical guide.
- Compare temperature settings of `0`, `0.7`, and `1.5` using the same prompt.
- Observe how instructions and sampling settings can change response style and variation.

**Technology:** Python, Groq API, Groq Python SDK, `python-dotenv`, `uv`.

### Day 03 — Token Usage in LLMs

[Project directory](week-01/day-03-token-usage/) · [Project README](week-01/day-03-token-usage/README.md)

A script that sends prompts of different lengths to a Groq-hosted model and extracts token-usage information from each API response.

**Implementation and concepts**
- Send three prompts with different expected response lengths.
- Read `prompt_tokens`, `completion_tokens`, and `total_tokens` from response usage metadata.
- Inspect the completion finish reason and configured generation limit.
- Relate token consumption to prompt size, generated output, context limits, and API usage.

**Technology:** Python, Groq API, Groq Python SDK, `python-dotenv`, `uv`.

---

## Week 02 — Prompt Engineering

### Day 06 — Customer Support Complaint Classification

[Project directory](week2/day6/) · [Project README](week2/day6/README.md)

A command-line exercise that asks a Groq-hosted model to classify a customer-support complaint into exactly one of four labels: `BILLING`, `TECHNICAL`, `RETURN`, or `OTHER`. The application validates the model's text response against the allowed categories before using it.

**Implementation and concepts**
- Organize the system prompt into role, task, constraints, output format, examples, and fallback sections.
- Keep application instructions separate from the customer complaint supplied as the user message.
- Use examples to clarify category boundaries, including the difference between billing refunds and refunds related to returned products.
- Validate the response in Python rather than assuming prompt instructions guarantee valid output.
- Test prompt construction and response validation without making a live model request.

**Technology:** Python, Groq API, Groq Python SDK, `python-dotenv`, `uv`, `pytest`.

**Testing boundary:** The included offline tests check prompt structure and category validation. They do not evaluate real-world classification accuracy or call the Groq API.

---

## Week 03 — Retrieval-Augmented Generation and Vector Search

### Day 11 — Introduction to RAG

[Project directory](week-03/day-11-RAG-intro/) · [Project README](week-03/day-11-RAG-intro/README.md)

A small RAG command-line example that retrieves facts from a hand-written Python dictionary using literal keyword matching, then supplies matching facts to a Groq-hosted model as context for an answer.

**Implementation and concepts**
- Use a simple dictionary as a small knowledge source.
- Retrieve facts when the question contains supported keywords such as `age` or `net worth`.
- Pass retrieved information to the language model in a system message.
- Return a no-information response when no supported keyword is found.

**Implementation boundary:** This introductory exercise uses static data and keyword retrieval. It does not use embeddings, semantic search, or a vector database.

**Technology:** Python, Groq API, Groq Python SDK, `python-dotenv`, `uv`, `pytest`.

### Day 12 — Text Embeddings and Semantic Search

[Project directory](week-03/day-12-RAG-Embeddings/) · [Project README](week-03/day-12-RAG-Embeddings/README.md)

Two experiments that use the Sentence Transformers model `all-MiniLM-L6-v2` to convert text into dense numerical vectors and compare or rank text using cosine similarity.

**Implementation and concepts**
- Encode two sentences and inspect their embedding dimensions and sample vector values.
- Calculate cosine similarity between sentence embeddings.
- Encode a natural-language query and a small in-memory document collection.
- Rank the sample documents by their similarity to the query.

**Implementation boundary:** The sample corpus and vectors are held in memory. The project does not include persistent vector storage or LLM-based answer generation.

**Technology:** Python, Sentence Transformers, `all-MiniLM-L6-v2`, NumPy, `uv`.

### Day 13 — End-to-End RAG: Employee Policy Assistant

[Project directory](week-03/day-13-End-to-End-RAG/) · [Project README](week-03/day-13-End-to-End-RAG/README.md)

A command-line employee-policy assistant that embeds a small in-memory policy collection, retrieves relevant records using cosine similarity, and sends the selected policy context to a Groq-hosted model to generate an answer.

**Implementation and concepts**
- Represent policy entries as documents with stable source identifiers.
- Generate document and query embeddings using Sentence Transformers.
- Rank documents with NumPy cosine similarity.
- Apply a configurable similarity threshold and top-K limit.
- Construct a context from retrieved policy entries and pass it to the LLM.
- Display the generated answer alongside source identifiers and similarity scores.
- Support both interactive and single-question command-line use.

**Implementation boundary:** The policy collection and document vectors are held in memory. This project does not use a persistent vector database, document-ingestion pipeline, chunker, or reranker.

**Technology:** Python, Sentence Transformers, `all-MiniLM-L6-v2`, NumPy, Groq API, `python-dotenv`, `uv`, `pytest`.

### Day 14 — Qdrant Vector Database and RAG Pipeline

[Project directory](week-03/day-14-Qdrant-Vector-Database/) · [Project README](week-03/day-14-Qdrant-Vector-Database/README.md)

An employee-policy question-answering application that stores Sentence Transformers embeddings in a Qdrant Cloud collection, retrieves the most similar policy statements, and sends the retrieved text to Groq as context for answer generation.

**Implementation and concepts**
- Connect to Qdrant Cloud and create or validate a vector collection.
- Use 384-dimensional embeddings from `all-MiniLM-L6-v2` with cosine distance.
- Store vectors with text payloads as Qdrant points.
- Upsert knowledge records using stable integer point IDs.
- Retrieve the top three semantically similar policy records.
- Display retrieved text and similarity scores.
- Supply retrieved text to Groq and provide a fallback when the context is empty.

**Implementation boundary:** The knowledge file contains a small set of policy statements, one per line. The project does not implement long-document chunking, metadata filtering, hybrid search, or a similarity threshold.

**Technology:** Python, Qdrant Cloud, `qdrant-client`, Sentence Transformers, `all-MiniLM-L6-v2`, Groq API, `python-dotenv`, `uv`, `pytest`.

### Day 15 — Qdrant RAG with Metadata Filtering

[Project directory](week-03/day15-qdrant-metadata-filtering/) · [Project README](week-03/day15-qdrant-metadata-filtering/README.md)

An extension of the Qdrant RAG workflow. It stores structured employee-policy records with metadata and demonstrates semantic retrieval constrained by an exact-match category filter.

**Implementation and concepts**
- Load policy records from `data/knowledge.json`.
- Generate 384-dimensional embeddings using `all-MiniLM-L6-v2`.
- Store vectors and original metadata (`text`, `category`, and `is_active`) in Qdrant point payloads.
- Create a keyword payload index on the `category` field.
- Perform top-K semantic search without a filter or with a category filter.
- Apply the filter inside the Qdrant search request, rather than filtering only after retrieval.
- Pass retrieved text to Groq for a context-grounded answer.

**Example categories:** `leave`, `workplace`, `reimbursement`, and `career`.

**Operational note:** The Day 15 README documents that its setup recreates the `knowledge_filter` collection when run. Do not use it against a collection containing data that must be retained.

**Technology:** Python, Qdrant Cloud, `qdrant-client`, Sentence Transformers, `all-MiniLM-L6-v2`, Groq API, `python-dotenv`, `uv`, `pytest`.

### Day 16 — RAG Chunking Strategies Lab

[Project directory](week-03/day-16-chunking-strategies/) · [Project README](week-03/day-16-chunking-strategies/README.md)

An educational comparison of text-splitting approaches used to prepare source text for downstream RAG indexing and retrieval. The application runs three LangChain-based splitting configurations on a sample document and includes a separate topic-label grouping demonstration.

**Implementation and concepts**
- Fixed-size character splitting using `CharacterTextSplitter`.
- Paragraph-aware splitting using blank-line separators.
- Recursive character splitting using the default separator hierarchy.
- Character-based overlap between recursive chunks.
- A comparison of chunk counts and character-length statistics.
- Inspection of how chunk boundaries affect text continuity.

**Semantic demonstration boundary:** The semantic example groups consecutive text segments using explicit topic labels. It is a conceptual, rule-based demonstration; it does not automatically infer topic changes, generate embeddings, calculate semantic similarity, or call an LLM.

**Technology:** Python, LangChain Text Splitters, `uv`, `pytest`.

---

## Concepts Covered

| Area | Concepts explored |
|---|---|
| LLM integration | Hosted model APIs, chat completions, message roles, credential configuration |
| Prompt engineering | System instructions, task constraints, examples, output formats, fallback rules |
| Generation controls | Temperature and response variation |
| Token usage | Prompt tokens, completion tokens, total usage, finish reasons |
| Output validation | Allowed-label validation and deterministic offline tests |
| Embeddings | Dense sentence vectors and embedding dimensions |
| Similarity search | Cosine similarity, ranking, top-K retrieval, similarity thresholds |
| RAG | Knowledge sources, retrieval, context construction, grounded generation |
| Vector databases | Qdrant collections, point IDs, payloads, upsert, cosine search |
| Metadata filtering | Payload fields, keyword indexes, exact-match category filters |
| Chunking | Fixed-size, paragraph-based, recursive splitting, character overlap, topic-label grouping |

## Technology Stack

The following tools and libraries appear in the projects in this repository.

| Category | Technologies |
|---|---|
| Programming language | Python |
| LLM provider and SDK | Groq API, Groq Python SDK |
| Embedding model | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector database | Qdrant Cloud, `qdrant-client` |
| Numerical computing | NumPy |
| Text splitting | LangChain Text Splitters |
| Configuration | `python-dotenv`, environment variables |
| Dependency management | `uv` |
| Testing | `pytest` |
| Version control | Git, GitHub |

## Repository Structure

```text
ai-engineering-projects/
├── week-01/
│   ├── day-01-llm-api/
│   ├── day-02-system-role_Temp/
│   └── day-03-token-usage/
├── week2/
│   └── day6/
├── week-03/
│   ├── day-11-RAG-intro/
│   ├── day-12-RAG-Embeddings/
│   ├── day-13-End-to-End-RAG/
│   ├── day-14-Qdrant-Vector-Database/
│   ├── day15-qdrant-metadata-filtering/
│   └── day-16-chunking-strategies/
└── README.md
```

Each project maintains its own dependency configuration and setup instructions. The detailed project README is the authoritative source for its exact run commands, environment variables, and tests.

## Getting Started

### Prerequisites

- Python version compatible with the selected project's `pyproject.toml`.
- [`uv`](https://docs.astral.sh/uv/) for project environment and dependency management.
- A Groq API key for projects that make hosted LLM calls.
- Qdrant Cloud URL and API key for the Day 14 and Day 15 applications.
- Network access for API requests and first-time downloads of local embedding models.

### Clone the repository

```bash
git clone https://github.com/ROBIN19920/ai-engineering-projects.git
cd ai-engineering-projects
```

### Run an individual project

Navigate to the project directory and read its README before installing dependencies. For example, to set up Day 13:

```bash
cd week-03/day-13-End-to-End-RAG
uv sync
cp .env.example .env
```

Add the required credentials to the local `.env` file, then follow that project's README. The Day 13 application can be started with:

```bash
uv run python main.py
```

Projects do not share a single environment or universal run command. Follow the instructions in the selected project's README. Never commit real API keys or local `.env` files.

## Engineering Practices

The projects demonstrate a growing set of practical development practices:

- Separate directories and dependency configurations for independent exercises.
- Environment variables for credentials instead of hardcoded API keys.
- `.env.example` files for documenting required configuration safely.
- Modular Python code that separates configuration, embeddings, retrieval, generation, and orchestration where appropriate.
- Unit tests, including mocked external services for deterministic offline checks.
- Project-level documentation describing architecture, setup, behavior, and limitations.

## Learning Approach

The learning process used throughout this repository is project-based:

1. Study one AI Engineering concept at a time.
2. Implement a focused Python exercise around that concept.
3. Inspect and experiment with the implementation.
4. Test local behavior and handle integration boundaries.
5. Document the architecture, setup, and limitations.

The overall progression moves from basic LLM API interactions and prompt design toward embeddings, retrieval, vector storage, metadata filtering, and chunk preparation for RAG systems.

---

**Repository:** [ROBIN19920/ai-engineering-projects](https://github.com/ROBIN19920/ai-engineering-projects)
