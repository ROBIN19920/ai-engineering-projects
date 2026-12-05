"""Curated employee policy documents used as the assistant's knowledge base."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    """A knowledge-base item with a stable citation identifier."""

    source_id: str
    content: str


POLICY_DOCUMENTS = (
    Document("leave-policy", "Employees receive 24 days of paid leave annually."),
    Document(
        "office-attendance-policy",
        "Employees work from the office on Tuesday, Wednesday, and Thursday. "
        "Monday and Friday are optional work-from-home days.",
    ),
    Document("gym-reimbursement-policy", "Employees receive ₹3,000 per month for gym reimbursement."),
    Document("internet-reimbursement-policy", "Employees can claim ₹2,000 per month for home internet."),
    Document("notice-period-policy", "Employees have a 90-day notice period."),
)
