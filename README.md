# AI Engineering Projects

A collection of hands-on projects documenting my journey in AI Engineering. This repository focuses on building applications powered by Large Language Models (LLMs), understanding API interactions, and experimenting with the core components used in LLM-powered applications.

Each project is developed, tested, and documented independently.

## Tech Stack

Technologies used across the projects:

- **Language:** Python
- **LLM Provider:** Groq API
- **LLM Integration:** Groq Python SDK
- **Environment and Dependency Management:** uv
- **Environment Variables:** python-dotenv
- **Version Control:** Git and GitHub

Additional technologies will be introduced as the projects progress.

## Repository Structure

```text
ai-engineering-projects/
│
├── week-01/
│   │
│   ├── day-01-llm-api/
│   │   ├── .env.example
│   │   ├── .gitignore
│   │   ├── main.py
│   │   ├── README.md
│   │   ├── pyproject.toml
│   │   └── uv.lock
│   │
│   ├── day-02-system-role_Temp/
│   │   ├── .env.example
│   │   ├── .gitignore
│   │   ├── README.md
│   │   ├── pyproject.toml
│   │   ├── sys_temp.py
│   │   ├── system_prompt_experiment.py
│   │   ├── temperature_experiment.py
│   │   └── uv.lock
│   │
│   └── day-03-token-usage/
│       ├── .gitignore
│       ├── .python-version
│       ├── README.md
│       ├── pyproject.toml
│       ├── tokens.py
│       ├── uv.lock
│       └── src/
│           └── day_03_token_usage/
│               └── __init__.py
│
└── README.md
```

## Projects

| Day | Project | Description | Key Concepts |
|---|---|---|---|
| 01 | [First LLM API Integration](week-01/day-01-llm-api/) | Build a Python application that sends prompts to a hosted LLM through the Groq API and retrieves generated responses. | API integration, Groq SDK, chat completions, environment variables |
| 02 | [System Roles and Temperature](week-01/day-02-system-role_Temp/) | Experiment with chat message roles, system prompts, and temperature to understand how instructions and generation parameters influence model responses. | System, user and assistant roles, message structure, system prompting, temperature |
| 03 | [Token Usage in LLMs](week-01/day-03-token-usage/) | Send prompts of different lengths to an LLM and inspect token usage statistics returned by the Groq API. | Prompt tokens, completion tokens, total tokens, finish reason, generation limits |

## Concepts Covered So Far

### 1. LLM API Integration
- Connecting Python applications to hosted language models.
- Initializing API clients.
- Sending chat completion requests.
- Retrieving generated responses.

### 2. Prompt Engineering Fundamentals
- Understanding system, user, and assistant roles.
- Structuring chat messages.
- Using system prompts to guide model behavior.
- Understanding temperature and response variation.

### 3. Token Usage and Management
- Understanding tokenization.
- Differentiating prompt tokens and completion tokens.
- Measuring total token consumption.
- Extracting token usage metadata from API responses.
- Understanding generation limits and finish reasons.

### 4. Development Workflow
- Managing Python environments with uv.
- Installing and managing project dependencies.
- Using environment variables for API credentials.
- Organizing independent Python projects.
- Tracking changes using Git and GitHub.

## Getting Started

Each project maintains its own dependencies and setup instructions.

To run a project:

1. Navigate to its directory.
2. Read its `README.md`.
3. Install dependencies using `uv sync`.
4. Configure the required environment variables.
5. Run the application using the instructions in its README.

Example:

```bash
cd week-01/day-03-token-usage

uv sync

uv run python tokens.py
```

A valid Groq API key and network access are required for projects that communicate with the Groq API.

## Repository Guidelines

- Each learning exercise is maintained in its own directory.
- Every project has its own README and dependency configuration.
- API keys and sensitive credentials must never be committed.
- Local `.env` files and `.venv` directories are excluded from version control.
- Implementations are built, tested, and documented as part of the learning process.
- Project documentation describes the actual implementation and concepts covered.

## Upcoming Areas of Exploration

As the learning journey progresses, this repository will expand into:

- Structured Outputs and Data Validation
- JSON and Pydantic
- Embeddings and Vector Databases
- Retrieval-Augmented Generation (RAG)
- AI Agents and Tool Calling
- LLM Application Development
- Evaluation and Observability
- Deployment of AI Applications

## Purpose

The objective of this repository is to develop practical AI Engineering skills by implementing, understanding, and documenting LLM-powered applications.

Each project represents a step in learning how to design, build, and improve real-world AI applications.
