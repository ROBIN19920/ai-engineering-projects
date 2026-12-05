import os

from dotenv import load_dotenv
from groq import Groq


def main():
    # Load the API key from .env; the key itself is never written in this file.
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

    client = Groq(api_key=api_key)
    model = "openai/gpt-oss-120b"

    # Keep these messages identical so temperature is the only changed setting.
    messages = [
        {
            "role": "system",
            "content": "You are a helpful teacher who explains concepts clearly.",
        },
        {
            "role": "user",
            "content": "Invent a short, memorable analogy for how a language model chooses its next word.",
        },
    ]

    # Compare a low, medium, and high temperature in three separate requests.
    temperatures = [0, 0.7, 1.5]

    for temperature in temperatures:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )

        answer = response.choices[0].message.content
        print(f"\n--- Temperature: {temperature} ---")
        print(answer)


if __name__ == "__main__":
    main()
