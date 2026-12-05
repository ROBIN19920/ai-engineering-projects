# Day 01 — First LLM API Integration

## Overview

A Python application that communicates with a Large Language Model through the Groq API.

The application sends a user prompt to a hosted LLM and retrieves the generated response.

## Technologies Used

- Python 3.11
- Groq API
- Groq Python SDK
- uv
- python-dotenv

## Project Structure

```text
day-01-llm-api/
├── .env.example
├── .gitignore
├── main.py
├── pyproject.toml
├── README.md
└── uv.lock
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project

```bash
cd week-01/day-01-llm-api
```

### 3. Create the environment

```bash
uv venv --python 3.11
source .venv/bin/activate
```

### 4. Install dependencies

```bash
uv sync
```

### 5. Configure environment variables

Create a `.env` file using `.env.example` as a reference.

Add your Groq API key:

```env
GROQ_API_KEY=your_api_key
```

### 6. Run the application

```bash
python main.py
```

## Implementation

The application:

1. Loads API credentials from environment variables.
2. Initialises the Groq API client.
3. Selects a language model.
4. Sends a chat completion request.
5. Extracts and displays the generated response.

## Security

API credentials are stored in a local `.env` file and excluded from version control.