import numpy as np

from src.embedder import (
    load_chunks,
    embed_texts
)

from src.chunker import count_tokens
from src.parser import PROCESSED_DIR


CONTEXT_BUDGET = 800


def build_context(chunks: list[dict]) -> str:

    return "\n\n".join(
        chunk["text"]
        for chunk in chunks
    )


class SemanticRetriever:

    def __init__(self, strategy: str):

        self.strategy = strategy

        self.chunks = load_chunks(strategy)

        embedding_path = (
            PROCESSED_DIR
            / f"{strategy}_embeddings.npy"
        )

        self.embeddings = np.load(
            embedding_path
        )

        if len(self.chunks) != len(self.embeddings):
            raise ValueError(
                "Chunk and embedding counts do not match"
            )


    def retrieve(
        self,
        question: str,
        token_budget: int = CONTEXT_BUDGET
    ) -> list[dict]:

        query_embedding = embed_texts(
            [question]
        )[0]

        scores = self.embeddings @ query_embedding

        ranked_indices = np.argsort(scores)[::-1]

        selected_chunks = []

        for index in ranked_indices:

            chunk = self.chunks[index].copy()

            chunk["score"] = float(scores[index])

            candidate_chunks = (
                selected_chunks + [chunk]
            )

            candidate_context = build_context(
                candidate_chunks
            )

            if count_tokens(candidate_context) > token_budget:
                continue

            selected_chunks.append(chunk)

        return selected_chunks


if __name__ == "__main__":

    question = input("Enter your question: ")

    for strategy in ["structure", "fixed"]:

        retriever = SemanticRetriever(strategy)

        chunks = retriever.retrieve(question)

        print(f"\n--- {strategy.upper()} ---")

        for rank, chunk in enumerate(chunks, start=1):

            print(f"\nRank: {rank}")

            print(f"Chunk ID: {chunk['chunk_id']}")

            print(f"Score: {chunk['score']:.4f}")

            print(f"Sources: {chunk['source_ids']}")

            print(f"Tokens: {chunk['token_count']}")

            print(chunk["text"])

        context = build_context(chunks)

        print(
            f"\nTotal context tokens: "
            f"{count_tokens(context)}"
        )