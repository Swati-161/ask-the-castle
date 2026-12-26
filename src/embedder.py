import json
import numpy as np

from sentence_transformers import SentenceTransformer
from src.parser import PROCESSED_DIR


EMBEDDING_MODEL = "all-MiniLM-L6-v2"

model = SentenceTransformer(
    EMBEDDING_MODEL,
    device="cpu"
)


def load_chunks(strategy: str):

    path = PROCESSED_DIR / f"{strategy}_chunks.json"

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def embed_texts(texts: list[str]) -> np.ndarray:

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 1
    )

    return embeddings


def build_embeddings(strategy: str):

    chunks = load_chunks(strategy)

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embed_texts(texts)

    output_path = (
        PROCESSED_DIR
        / f"{strategy}_embeddings.npy"
    )

    np.save(output_path, embeddings)

    print(f"\nStrategy: {strategy}")
    print(f"Number of chunks: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":

    for strategy in ["structure", "fixed"]:
        build_embeddings(strategy)