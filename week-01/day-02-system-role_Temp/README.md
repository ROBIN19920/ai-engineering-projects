# Day 02: System Roles and Temperature

## Project Overview

This project demonstrates how chat message roles, system prompts, and the temperature parameter shape responses from a language model. It uses the Groq Python SDK to submit chat completion requests and compares outputs while changing one input at a time.

## Concepts Covered

- **System, user, and assistant roles:** System messages provide instructions, user messages provide requests, and the assistant role represents the model's generated response.
- **Message structure:** Chat requests use an ordered list of messages. Each message contains a `role` and `content` field.
- **System prompts:** Instructions in the system message can guide the assistant's role, tone, and response style.
- **Temperature:** This generation parameter influences response variation. Lower values tend to produce more predictable outputs, while higher values allow more variation.

## Technologies

- Python 3.14+
- Groq Python SDK (`groq`)
- `python-dotenv`
- `uv` for dependency and environment management

## Project Structure

```text
day-02-system-role_Temp/
├── .env.example
├── .gitignore
├── README.md
├── pyproject.toml
├── sys_temp.py
├── system_prompt_experiment.py
├── temperature_experiment.py
└── uv.lock
```

## Installation

From the project directory, install the dependencies and create the project environment with:

```bash
uv sync
```

## Environment Configuration

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Add your Groq API key to the `GROQ_API_KEY` variable in `.env`. The Python scripts load this value with `python-dotenv`; they stop with an error if it is missing. `.env` is excluded from version control. Keep the key in the local environment file and out of source code and commits.

## Experiments

Run each script from the project directory:

```bash
uv run python sys_temp.py
uv run python system_prompt_experiment.py
uv run python temperature_experiment.py
```

Each script sends requests to the Groq API and requires a valid API key and network access.

### `sys_temp.py`

Provides a single baseline chat completion. It sends a system instruction and a user request, uses temperature `0`, and prints the assistant response.

### `system_prompt_experiment.py`

Sends the same user request with three different system prompts: concise explainer, patient tutor, and technical guide. The model and temperature remain fixed across requests so the system prompt is the primary variable being compared.

### `temperature_experiment.py`

Sends the same system and user messages at temperatures `0`, `0.7`, and `1.5`. The messages and model remain fixed so the experiment demonstrates how changing temperature may affect response variation.
