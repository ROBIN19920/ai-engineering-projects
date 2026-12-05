"""Choose which Day 12 embedding experiment to run."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run one of two experiments: inspect sentence embeddings, or "
            "search a small document collection by meaning."
        )
    )
    parser.add_argument(
        "experiment",
        choices=("embeddings", "search"),
        help="'embeddings' compares two sentences; 'search' ranks sample documents.",
    )
    args = parser.parse_args()

    if args.experiment == "embeddings":
        from embed_rag import main as run_embeddings

        run_embeddings()
    else:
        from semantic_search import main as run_search

        run_search()


if __name__ == "__main__":
    main()
