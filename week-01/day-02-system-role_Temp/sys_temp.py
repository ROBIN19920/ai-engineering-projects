import os

from dotenv import load_dotenv
from groq import Groq

# Read GROQ_API_KEY from the local .env file into the process environment.
load_dotenv()

# Keep the API key outside the source code so it is not committed to Git.
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY is missing. Add it to your .env file.")

# The Groq SDK client uses this key to authenticate API requests.
client = Groq(api_key=my_api_key)

# Use the same model as the instructor's Day 2 example.
model = "openai/gpt-oss-120b"

# A system message sets the assistant's role and response rules.
message_system = {
    "role": "system",
    "content": (
        "You are a brand manager who suggests a name for my company. "
        "The name should be one word. Suggest only one name."
    ),
}

# The user message contains the task the assistant should answer.
message = {
    "role": "user",
    "content": "Suggest a name for my clothing company",
}

# The API receives the system instruction before the user's request.
messages = [message_system, message]

# A temperature of 0 makes generation less varied for this example.
response = client.chat.completions.create(
    model=model,
    messages=messages,
    temperature=0,
)

# The first choice contains the assistant's generated answer.
answer = response.choices[0].message.content

print("#######################################")
print(answer)
