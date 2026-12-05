# Day 11 — Introduction to RAG

A small, educational Retrieval-Augmented Generation (RAG) command-line program. It looks up facts in a hand-written Python dictionary and gives the matching context to the GPT-OSS 120B model through Groq's API.

## What is RAG?

Retrieval-Augmented Generation combines two steps: retrieve useful information from a knowledge source, then provide that information to a language model while it generates an answer. In this example the retrieval source is a tiny Python dictionary.

RAG is useful when a model needs information supplied by an application, such as private or recently updated reference material. Supplying relevant context can help ground an answer, though it does not guarantee correctness.

## How this project works

```mermaid
flowchart TD
    A[User enters a question] --> B{Exit or empty?}
    B -- Exit --> C[End]
    B -- Empty --> A
    B -- Question --> D[Keyword retrieval from dictionary]
    D --> E{Matching fact found?}
    E -- No --> F[Return no-information message]
    E -- Yes --> G[Add retrieved facts to system message]
    G --> H[Groq chat completion]
    H --> I[Print answer]
    F --> A
    I --> A
```

The knowledge base in `rag_intro.py` contains fictional sample data about Maya Chen: her age and estimated net worth. `retrieve_info(question)` searches for the literal keywords `age` and `net worth` in the question, ignoring letter case. It returns all matching facts joined into one context string, or `None` when no keyword matches. `ask_llm(question)` stops with a clear response if no fact matches. Otherwise, it places the retrieved context in a system message that tells the model to use only that context and not invent facts, then sends that system message and the user's question to Groq's API. The configured model is `openai/gpt-oss-120b` (GPT-OSS 120B), accessed through Groq. The model's answer is returned to the command-line loop.

This implementation uses manually defined data and simple keyword-based retrieval. It does not use embeddings, a vector database, semantic search, or advanced RAG techniques.

## Technologies

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for environment and dependency management
- `groq` for chat completions
- `python-dotenv` for loading the API key from `.env`

## Project structure

```text
day-11-RAG-intro/
├── .python-version  # Python version selected by uv
├── .env.example     # Placeholder showing the required environment variable
├── .gitignore       # Local secrets, virtual environment, and Python cache exclusions
├── README.md        # Setup, workflow, and learning notes
├── main.py          # Application entry point
├── rag_intro.py     # Knowledge base, retrieval, generation, and input loop
├── test_rag_intro.py # Unit tests for retrieval and no-context behavior
├── pyproject.toml   # Project metadata and dependencies
└── uv.lock          # Exact resolved dependency versions
```

## Setup

Prerequisites: Python 3.11+ and `uv` installed, plus a Groq API key for model-generated answers.

From this directory, install dependencies and create the virtual environment:

```bash
uv sync
```

Copy `.env.example` to `.env` and replace the placeholder with your own key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Keep `.env` private; it is excluded by `.gitignore`. Never put a real key in source code or commit it.

## Run

```bash
uv run main.py
```

Example interaction (the generated wording may vary):

```text
Ask about Maya Chen's age or net worth. Type 'exit' or 'quit' to stop.

Question: What is Maya's age?
Maya Chen is 32 years old.

Question: What is Maya's net worth?
Maya Chen's net worth is estimated at $4 million.

Question: What is Maya's favorite color?
I don't have relevant information to answer that question.

Question: exit
Goodbye!
```

## Limitations and next steps

Keyword retrieval only finds literal terms, so a question such as “How old is Maya?” will not match `age`. The sample data is static. The language model can still misunderstand the question even when given the right facts. These limitations make the simple retrieval step visible for learning.

Future learning directions include expanding the knowledge base, improving matching with synonyms, then studying document chunking, embeddings, vector search, and evaluation as separate steps. Those techniques are outside this project's implementation.

## Concepts learned

- The retrieval and generation stages of a basic RAG flow
- Python dictionaries, loops, conditionals, functions, and type hints
- Loading configuration from environment variables
- Sending system and user messages to a chat completion API
- Why grounding prompts in retrieved context can help constrain an answer
