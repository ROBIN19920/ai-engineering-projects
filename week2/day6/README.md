# Week 2, Day 6: Prompt Engineering

## Overview

This small command-line exercise asks a Groq-hosted language model to classify one customer support complaint. The model must return exactly one label: `BILLING`, `TECHNICAL`, `RETURN`, or `OTHER`. It demonstrates how prompt structure and ordinary Python validation work together: the prompt guides the model, while the program rejects responses outside the allowed set.

The project preserves the original Groq chat-completions approach and the local model setting, `openai/gpt-oss-120b`.

## Learning objectives

- Organize a classification prompt into role, task, constraints, output format, examples, and fallback sections.
- Separate application rules in a system message from customer input in a user message.
- Use examples to clarify close category boundaries.
- Load an API key from the environment instead of source code.
- Validate an LLM response before using it.
- Test prompt construction and validation without making a paid or network API call.

## Technologies

- Python 3.10 or newer
- [uv](https://docs.astral.sh/uv/) for environment and dependency management
- Groq Python SDK for the chat-completions API
- `python-dotenv` for loading a local `.env` file
- `pytest` for offline tests

## Project structure

```text
week2/day6/
├── .env.example       # Name of the required environment variable
├── prompt_eng.py      # Prompt, Groq call, and response validation
├── pyproject.toml     # Project metadata and dependencies
├── README.md          # Setup and learning notes
├── test_prompts.py    # Offline prompt and validation tests
└── uv.lock            # Exact resolved dependency versions
```

## How the prompt is organised

The system message contains six labeled sections so each instruction has one job:

1. **ROLE** establishes that the model is classifying complaints, not replying as a support agent.
2. **TASK** tells it to select the primary issue.
3. **CONSTRAINTS** defines all four categories, including the distinction between payment problems and returns. A payment or invoice issue is `BILLING`; a request to send a product back, or a refund for an already returned item, is `RETURN`.
4. **OUTPUT FORMAT** limits the answer to one uppercase category and forbids explanations.
5. **EXAMPLES** demonstrate each category plus less obvious cases, such as a pending return refund, an unrelated complaint, and a vague complaint.
6. **FALLBACK** says to use `OTHER` when the details do not support a category.

The user's complaint is sent as a separate user message. This keeps the stable application rules apart from data that changes on every call.

## Zero-shot, one-shot, and few-shot prompting

- **Zero-shot** means asking the model to do a task without worked examples. The instruction alone may leave category boundaries unclear.
- **One-shot** provides one input and desired output example. It demonstrates a pattern, but may not cover all four classes.
- **Few-shot** provides several examples. This prompt uses examples across the categories and includes ambiguous and unrelated cases so the model sees how the boundaries should work.

Examples guide the model; they do not train or permanently change it. The fixed Python tests check prompt shape and response validation, not model accuracy.

## Markdown versus XML organisation

This exercise uses Markdown headings such as `# ROLE` and `# EXAMPLES`. They are readable in a Python string and easy to maintain. XML-style tags such as `<role>...</role>` can also mark sections clearly, especially when the prompt contains nested or untrusted text. Neither format is a special guarantee of correct behavior; use one consistent structure that makes boundaries easy to see. This prompt does not need nested markup, so headings are sufficient.

## Positive versus negative instructions

Positive instructions say what the model should do: choose the primary issue and return one of four labels. Negative instructions forbid likely failure modes: do not invent facts, explain the label, or add punctuation. A concise combination of both is useful here because the output is consumed by code. Prompt rules still are not a security boundary; Python validates the returned value.

## Groq API integration and data flow

`classify_complaint()` validates the input and prepares messages, loads `GROQ_API_KEY`, creates a Groq client, and sends a chat-completions request using the central `MODEL` setting. The returned message text is passed to `validate_category()`. API connection and API status errors are raised as a clear `RuntimeError`; missing credentials, empty answers, and malformed labels also produce explicit errors.

The module does not make a request when imported. That keeps tests offline and avoids requiring a key merely to inspect the prompt. The model name is centralized near the top of `prompt_eng.py` so it can be changed in one place if there is a compatibility reason.

## Installation

From this directory:

```bash
uv sync
```

This creates or updates the project virtual environment and installs runtime and development dependencies from `pyproject.toml` and `uv.lock`.

## Environment configuration

Copy `.env.example` to `.env`, then replace the placeholder with your own Groq API key:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

Keep the real key private. The repository's root `.gitignore` excludes `.env` files. The example file is safe to commit because it contains only a placeholder.

## Run the example

```bash
uv run python prompt_eng.py
```

The script uses the sample complaint in its `__main__` block:

```text
I returned my headphones, but my refund has not arrived.
```

Expected output shape (the model's exact answer is not asserted by a test):

```text
Classification: RETURN
```

To classify a different complaint from Python, import and call `classify_complaint("...")`.

## Tests

```bash
uv run pytest
```

The tests cover refund timing, overheating, an incorrect charge, a return request, an unrelated complaint, and an unclear complaint as sample inputs. They also check the six prompt sections and test accepted, empty, and malformed model responses. They do not call Groq or claim that a specific model response is guaranteed.

## Limitations

- Language models can still choose the wrong category or follow examples inconsistently.
- The fixed tests verify local message construction and output shape; they do not measure real-world classification accuracy.
- `OTHER` combines unrelated and too-vague complaints, which may not be detailed enough for a real support workflow.
- The program reports invalid output rather than retrying, asking a person for clarification, or recording a confidence score.
- A prompt is not a substitute for evaluating model behavior on a representative, labeled dataset.
