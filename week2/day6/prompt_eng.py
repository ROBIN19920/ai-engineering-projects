"""Classify customer support complaints with a Groq chat completion."""

import os

from dotenv import load_dotenv
from groq import APIConnectionError, APIError, Groq

MODEL = "openai/gpt-oss-120b"
ALLOWED_CATEGORIES = ("BILLING", "TECHNICAL", "RETURN", "OTHER")

# Keep the reusable classification rules in the system message. Examples make
# the boundary between a payment issue and a product return explicit.
SYSTEM_PROMPT = """# ROLE
You are a customer support complaint classifier.

# TASK
Choose the one category that best describes the customer's primary issue.

# CONSTRAINTS
- BILLING: charges, invoices, payments, or payment refunds not tied to returning a product.
- TECHNICAL: a product, software, or service is broken, malfunctioning, or difficult to use.
- RETURN: the customer wants to send a product back, or asks about a refund because a product was returned.
- OTHER: the complaint does not fit the categories above.
- If a complaint mentions more than one issue, classify the main request. Do not infer facts.

# OUTPUT FORMAT
Return exactly one of these uppercase words: BILLING, TECHNICAL, RETURN, OTHER.
Do not include punctuation, explanations, or any other text.

# EXAMPLES
Complaint: I was charged twice for my monthly plan.
Category: BILLING

Complaint: My laptop overheats and shuts down.
Category: TECHNICAL

Complaint: I want to return these headphones because they do not fit.
Category: RETURN

Complaint: I sent the headphones back last week, but the refund has not arrived.
Category: RETURN

Complaint: I was charged for a subscription I already cancelled; please reverse the charge.
Category: BILLING

Complaint: My neighbor keeps playing loud music at night.
Category: OTHER

Complaint: I need help with my order.
Category: OTHER

# FALLBACK
When the complaint is unclear and no category is supported by its details, return OTHER.
For ambiguous complaints, use the clearest stated request; if none is clear, return OTHER."""


def build_messages(complaint: str) -> list[dict[str, str]]:
    """Create separate system rules and user-provided complaint messages."""
    if not complaint.strip():
        raise ValueError("Complaint must not be empty.")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": complaint.strip()},
    ]


def validate_category(response: str | None) -> str:
    """Return a normalized category or raise when the model output is invalid."""
    if response is None or not response.strip():
        raise ValueError("The model returned an empty response.")

    category = response.strip().upper()
    if category not in ALLOWED_CATEGORIES:
        raise ValueError(
            f"Invalid model response {response!r}; expected one of "
            f"{', '.join(ALLOWED_CATEGORIES)}."
        )
    return category


def classify_complaint(complaint: str) -> str:
    """Send one complaint to Groq and return a validated category.

    Loading credentials here keeps importing this module safe for local tests.
    """
    messages = build_messages(complaint)
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to a local .env file or your environment."
        )

    client = Groq(api_key=api_key)
    try:
        response = client.chat.completions.create(model=MODEL, messages=messages)
    except (APIConnectionError, APIError) as exc:
        raise RuntimeError(f"Groq request failed: {exc}") from exc

    # A successful API response can still contain no message text.
    if not response.choices:
        raise ValueError("The model response did not contain a completion choice.")

    answer = response.choices[0].message.content
    return validate_category(answer)


if __name__ == "__main__":
    example_complaint = "I returned my headphones, but my refund has not arrived."
    try:
        category = classify_complaint(example_complaint)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(f"Could not classify complaint: {exc}") from exc

    print("Classification:", category)
