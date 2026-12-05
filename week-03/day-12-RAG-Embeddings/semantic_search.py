"""Rank a tiny document collection by similarity to a natural-language query."""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
DOCUMENTS = [
    "Python is a popular programming language for data science and machine learning.",
    "A balanced diet and regular exercise support long-term health.",
    "Sentence embeddings represent text as vectors that capture aspects of meaning.",
    "Semantic search finds relevant documents by comparing the meaning of text.",
    "The Pacific Ocean is the largest and deepest ocean on Earth.",
    "Cosine similarity compares the direction of two vectors, regardless of their length.",
]
QUERY = "How can I find text documents that mean the same thing as my question?"


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Calculate cosine similarity using NumPy, with checks for invalid vectors."""
    vector_a = np.asarray(vector_a, dtype=float)
    vector_b = np.asarray(vector_b, dtype=float)
    if vector_a.ndim != 1 or vector_b.ndim != 1:
        raise ValueError("Cosine similarity expects one-dimensional vectors.")
    if vector_a.size == 0 or vector_b.size == 0:
        raise ValueError("Cosine similarity cannot compare empty vectors.")
    if vector_a.shape != vector_b.shape:
        raise ValueError("The vectors must have the same number of values.")
    magnitude_product = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if magnitude_product == 0:
        raise ValueError("Cosine similarity is undefined for a zero vector.")
    return float(np.dot(vector_a, vector_b) / magnitude_product)


def main() -> None:
    if not DOCUMENTS or any(not document.strip() for document in DOCUMENTS):
        raise ValueError("The document collection must contain non-empty text.")
    if not QUERY.strip():
        raise ValueError("The search query must not be empty.")

    model = SentenceTransformer(MODEL_NAME)
    # Encode the corpus together, then encode the query in the same vector space.
    document_vectors = model.encode(DOCUMENTS, convert_to_numpy=True)
    query_vector = model.encode(QUERY, convert_to_numpy=True)

    scored_documents = [
        (cosine_similarity(query_vector, document_vector), document)
        for document, document_vector in zip(DOCUMENTS, document_vectors)
    ]
    ranked_documents = sorted(scored_documents, key=lambda item: item[0], reverse=True)

    print(f"Query: {QUERY}\n")
    print("Top three matches:")
    for rank, (score, document) in enumerate(ranked_documents[:3], start=1):
        print(f"{rank}. {document}\n   Similarity: {score:.4f}")


if __name__ == "__main__":
    main()
