"""Transparent topic-label grouping; this is not automated semantic chunking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TopicSegment:
    """A text segment with a topic label supplied by the educator."""

    topic: str
    text: str


SAMPLE_SEGMENTS = [
    TopicSegment("iPhone specifications", "The iPhone has a high-resolution display and a multi-lens camera system."),
    TopicSegment("iPhone specifications", "Its processor supports demanding apps, and its battery is designed for all-day use."),
    TopicSegment("Apple financial information", "Apple reported revenue, operating income, and net income for the fiscal year."),
    TopicSegment("Apple financial information", "Investors compare these figures across reporting periods to understand business performance."),
]
LIMITATION = (
    "Educational demonstration only: topic labels are supplied explicitly. "
    "No embeddings, similarity calculations, or automatic semantic decisions are used."
)


def group_by_topic(segments: list[TopicSegment]) -> list[str]:
    """Group consecutive segments with the same explicit topic label."""
    chunks: list[str] = []
    current_topic: str | None = None
    current_text: list[str] = []

    def flush() -> None:
        if current_text and current_topic:
            chunks.append(f"Topic: {current_topic}\n" + " ".join(current_text))

    for segment in segments:
        if not segment.topic.strip() or not segment.text.strip():
            raise ValueError("Each semantic demo segment needs a topic and text")
        if current_topic is not None and segment.topic != current_topic:
            flush()
            current_text = []
        current_topic = segment.topic
        current_text.append(segment.text.strip())
    flush()
    return chunks
