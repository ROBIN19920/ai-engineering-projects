"""Chunk statistics and terminal-friendly comparison reporting."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkStatistics:
    strategy: str
    chunk_count: int
    lengths: list[int]
    average: float
    minimum: int
    maximum: int


def calculate_statistics(strategy: str, chunks: list[str]) -> ChunkStatistics:
    """Calculate character counts and summary statistics for a strategy."""
    lengths = [len(chunk) for chunk in chunks]
    return ChunkStatistics(
        strategy=strategy,
        chunk_count=len(chunks),
        lengths=lengths,
        average=sum(lengths) / len(lengths) if lengths else 0.0,
        minimum=min(lengths, default=0),
        maximum=max(lengths, default=0),
    )


def format_comparison(results: dict[str, list[str]]) -> str:
    """Return a readable table with every requested character statistic."""
    rows = [calculate_statistics(name, chunks) for name, chunks in results.items()]
    header = f"{'Strategy':<30} {'Chunks':>6} {'Avg chars':>10} {'Min':>6} {'Max':>6}  Per-chunk character counts"
    divider = "-" * len(header)
    lines = [header, divider]
    for row in rows:
        counts = ", ".join(map(str, row.lengths)) or "—"
        lines.append(
            f"{row.strategy:<30} {row.chunk_count:>6} {row.average:>10.1f} "
            f"{row.minimum:>6} {row.maximum:>6}  {counts}"
        )
    return "\n".join(lines)
