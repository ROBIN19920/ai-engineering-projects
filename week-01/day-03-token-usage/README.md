
# Day 03 - Token Usage in LLMs

## Overview

This project demonstrates how to measure token consumption when interacting with an LLM through the Groq API.

It sends three different prompts to the model and extracts token usage statistics from the API response.

## Concepts Covered

- Tokenization
- Prompt tokens
- Completion tokens
- Total token usage
- API response metadata
- Finish reason
- Maximum generation tokens

## Technologies

- Python 3.11
- Groq API
- uv
- python-dotenv

## Project Structure

```text
day-03-token-usage/
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
└── tokens.py
```

## Setup

1. Clone the repository.
2. Navigate to this project directory.
3. Create a virtual environment:

   `uv venv --python 3.11`

4. Install dependencies:

   `uv sync`

5. Create a `.env` file and configure:

   `GROQ_API_KEY=your_api_key`

6. Run:

   `uv run python tokens.py`

## Token Metrics

The project extracts:

- `prompt_tokens`: Input tokens.
- `completion_tokens`: Generated output tokens.
- `total_tokens`: Combined token usage.

## Learning Objective

Understand how LLM API token usage works and why it matters for API costs, context limits, and application efficiency.
