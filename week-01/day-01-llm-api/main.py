import os

from dotenv import load_dotenv
from groq import Groq


def main():
    # Load environment variables
    load_dotenv()

    # Retrieve API key
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing")

    # Initialise Groq client
    client = Groq(api_key=api_key)

    # Select model
    model = "openai/gpt-oss-120b"

    # Prepare messages
    messages = [
        {
            "role": "user",
            "content": "Explain Large Language Models."
        }
    ]

    # Send API request
    response = client.chat.completions.create(
        model=model,
        messages=messages
    )

    # Extract response
    answer = response.choices[0].message.content

    print(answer)


if __name__ == "__main__":
    main()