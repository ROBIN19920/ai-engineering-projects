
import os

from dotenv import load_dotenv
from groq import Groq

# Load environment variables from .env
load_dotenv()

# Retrieve API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")

# Initialize Groq client
client = Groq(api_key=api_key)

# Model configuration
model = "openai/gpt-oss-120b"
role = "user"

# Three different prompts
prompt1 = "Hi!"

prompt2 = (
    "Explain time travel in detail "
    "but under 100 words."
)

prompt3 = "Write a 1000 word essay on Machine learning."

prompts = [prompt1, prompt2, prompt3]

# Send each prompt to the model
for prompt in prompts:

    message = {
        "role": role,
        "content": prompt
    }

    messages = [message]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=5000
    )

    # Extract token usage
    usage = response.usage

    print(f"\nPrompt: {prompt}")
    print(f"Prompt tokens: {usage.prompt_tokens}")
    print(f"Completion tokens: {usage.completion_tokens}")
    print(f"Total tokens: {usage.total_tokens}")
    print(f"Finish reason: {response.choices[0].finish_reason}")
    print("Response:", response.choices[0].message.content)
