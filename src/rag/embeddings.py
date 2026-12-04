from pathlib import Path

import numpy as np

from src.rag.pdf_processor import (
    chunk_pages,
    extract_pdf_pages,
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def validate_embeddings(embeddings, count):
    vectors = np.asarray(embeddings)
    if vectors.shape != (count, 384) or not np.isfinite(vectors).all():
        raise ValueError("Expected finite 384-dimensional embeddings")
    return vectors


def main():
    pages = extract_pdf_pages(
        str(Path(__file__).resolve().parents[2] / "data/documents/sample_report.pdf")
    )

    chunks = chunk_pages(pages)

    if not chunks:
        raise ValueError("No text chunks extracted")

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["content"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    validate_embeddings(embeddings, len(chunks))

    print("Number of chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\nFirst vector values:")
    print(embeddings[0][:10])


if __name__ == "__main__":
    main()
