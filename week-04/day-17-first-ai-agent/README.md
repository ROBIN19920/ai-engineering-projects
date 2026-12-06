# Day 17 — First AI Agent

## Project overview

This command-line AI research agent uses Groq's `openai/gpt-oss-120b` model to answer a question. The model can request one of two Python functions: a Tavily web search for current information or a restricted arithmetic calculator. The application runs the requested function, returns its result to the model, and repeats until the model provides a final answer or the iteration limit is reached.

## Problem statement

A language model can answer from its training but may not know changing facts and can make arithmetic mistakes. This project demonstrates how function calling lets an application connect a model to specific external actions and return their results for the model to use.

## Features

- Groq chat completions using `openai/gpt-oss-120b`.
- Web search through Tavily with up to three basic-depth results.
- Basic arithmetic evaluated from a restricted Python syntax tree; arbitrary Python built-ins and expressions are not available.
- A maximum of five tool-calling iterations by default.
- API keys loaded from a local `.env` file and clear missing-key messages.
- A simple interactive command-line interface.

## How the AI agent works

`main.py` loads `.env` values, prompts for one question, and calls `run_agent()`. The function starts a conversation with a system instruction and user question, then sends those messages and the two JSON-schema tool definitions to Groq. If Groq returns a final answer, it is printed. If it requests tools, the program decodes each request's JSON arguments, looks up the named function in `AVAILABLE_TOOLS`, runs it, and adds a tool message with the matching `tool_call_id`. Groq receives the updated conversation on the next iteration, allowing it to use the observations to form an answer or request another tool.

The conversation exists only while that one question is being processed. It is not saved between runs.

To keep a research question from repeating the same search until the iteration limit, the agent offers `web_search` again only when the first search fails or returns no results. After a successful search it can still calculate and then synthesize the answer. If the model's final response omits a result URL, the application adds the search source links to the answer.

## Architecture

```mermaid
flowchart TD
    A[User question in CLI] --> B[run_agent builds messages and tool schemas]
    B --> C[Groq GPT-OSS 120B]
    C --> D{Tool call requested?}
    D -- No --> E[Print final answer]
    D -- Yes --> F[Parse JSON arguments]
    F --> G{Requested function}
    G --> H[web_search: Tavily]
    G --> I[calculate: restricted arithmetic]
    H --> J[Append result with tool_call_id]
    I --> J
    J --> C
```

## Tools

### `web_search(query: str) -> str`

Calls Tavily with `max_results=3` and `search_depth="basic"`. It formats each result with its title, URL, and content. Search failures are returned as readable tool results so the model can describe the problem.

### `calculate(expression: str) -> str`

Parses basic arithmetic with Python's `ast` module and evaluates only numeric constants, parentheses, unary plus/minus, and the operators `+`, `-`, `*`, `/`, `//`, `%`, and `**`. Names, function calls, and other Python syntax are rejected. This keeps evaluation limited to arithmetic rather than exposing general Python execution.

## Technology stack

- Python 3.11 or newer
- `uv` for dependency and virtual environment management
- `groq` for model requests and function calling
- `tavily-python` for web search
- `python-dotenv` for loading environment variables

## Project structure

```text
day-17-first-ai-agent/
├── main.py          # Tool functions, schemas, agent loop, and CLI entry point
├── .env.example     # Required API key names with placeholders
├── .gitignore       # Excludes local secrets and Python-generated files
├── .python-version  # Python version selected by uv
├── pyproject.toml   # Project metadata and dependencies
├── uv.lock          # Exact resolved dependency versions
└── README.md        # Setup, architecture, and learning notes
```

## Prerequisites

- Python 3.11 or newer
- `uv` installed
- A Groq API key and a Tavily API key

## API key setup

Copy `.env.example` to `.env` in this directory, then replace the placeholders with your keys:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

The application loads these values with `load_dotenv()`. Keep `.env` private; `.gitignore` excludes it from Git.

## Installation

From this project directory, install the locked dependencies and create the virtual environment:

```bash
uv sync
```

## Run the project

```bash
uv run main.py
```

Enter a question when prompted. Example queries:

- `What are the latest updates to Python?`
- `Calculate (18 * 7) + 24.`
- `Find recent information about reusable rockets, then calculate 3 launches per month for 12 months.`

## Expected execution workflow

1. The user enters one question in the CLI.
2. The application sends the question, system prompt, and tool schemas to Groq.
3. Groq either responds directly or returns one or more tool calls.
4. The application runs each requested function and adds its result under the corresponding tool-call ID. After a successful web search, later iterations can use the calculator or produce the final answer without repeating that search.
5. The application sends the updated conversation back to Groq.
6. Groq provides a final response, or the loop stops after five iterations.

Tool calls are model requests, not direct execution by Groq. The Python application selects and runs only functions present in `AVAILABLE_TOOLS`.

## Limitations

- Web search requires working network access and a valid Tavily API key; model responses require a valid Groq API key.
- Search results and model answers may be incomplete or inaccurate. Check cited sources for important claims.
- The calculator supports basic arithmetic only, with no variables, functions, or symbolic math.
- The agent handles one question per run and does not save conversation history or memory.
- The iteration limit prevents unlimited tool-call loops but may be too small for complex research.

## Concepts learned

- JSON schemas describe functions a model may request.
- The application, rather than the model, executes each tool.
- `tool_call_id` links a function result to the request that produced it.
- A loop lets the model inspect tool output and decide whether it needs another action.
- Environment variables keep credentials out of source code.
