import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"


def llm_ans(prompt: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response.choices[0].message.content or ""


good_prompt = """
# ROLE
You are a customer support classification system.

# TASK
Classify the complaint into one category.

# CONSTRAINTS
Choose only from BILLING, TECHNICAL, RETURN, OTHER.
Choose the primary issue.
Do not invent information.

# OUTPUT FORMAT
Return exactly one category in uppercase.
No explanations.

# EXAMPLES
Complaint: My refund is pending.
Category: RETURN

Complaint: My laptop screen is flickering.
Category: TECHNICAL

Complaint: I was charged twice.
Category: BILLING

# FALLBACK
For unrelated or unclear complaints, return OTHER.

# CUSTOMER COMPLAINT
My marriage is broke.
"""


if __name__ == "__main__":
    answer = llm_ans(good_prompt)
    print("Classification:", answer)