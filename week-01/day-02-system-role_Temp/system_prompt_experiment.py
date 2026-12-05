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
    user_message = "Explain temperature in language models to a beginner."

    # Each system instruction gives the same user request a different style.
    system_prompts = [
        (
            "Concise explainer",
            "You are a concise teacher. Explain ideas in at most three sentences.",
        ),
        (
            "Patient tutor",
            "You are a patient tutor. Use a simple analogy and explain unfamiliar terms.",
        ),
        (
            "Technical guide",
            "You are a technical guide. Give a precise explanation and one practical example.",
        ),
    ]

    # Keep model, user message, and temperature fixed so the system prompt is
    # the main input that changes between these API requests.
    for label, system_prompt in system_prompts:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.7,
        )

        answer = response.choices[0].message.content
        print(f"\n--- {label} ---")
        print(answer)


if __name__ == "__main__":
    main()
