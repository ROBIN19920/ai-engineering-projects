"""Create sentence embeddings and compare them with cosine similarity."""

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Return cosine similarity for two non-empty, same-shaped vectors."""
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

    # The dot product measures alignment; dividing by magnitudes removes length effects.
    return float(np.dot(vector_a, vector_b) / magnitude_product)


def main() -> None:
    sentences = [
        "A dog is playing in the park.",
        "A puppy is running outside in a grassy field.",
    ]
    if len(sentences) != 2 or any(not text.strip() for text in sentences):
        raise ValueError("Provide exactly two non-empty sentences.")

    # SentenceTransformer maps each whole sentence to a numeric vector.
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(sentences, convert_to_numpy=True)

    for index, embedding in enumerate(embeddings, start=1):
        print(f"Sentence {index}: {sentences[index - 1]}")
        print(f"Embedding dimensions: {embedding.shape[0]}")
        print(f"First 10 values: {np.array2string(embedding[:10], precision=4)}")

    score = cosine_similarity(embeddings[0], embeddings[1])
    print(f"\nCosine similarity: {score:.4f}")
    print("A higher score means the vectors point in a more similar direction.")


if __name__ == "__main__":
    main()
