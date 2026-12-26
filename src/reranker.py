import torch
import numpy as np
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-12-v2"

class Reranker:

    def __init__(self):

        self.model = CrossEncoder(
            RERANKER_MODEL,
            device="cpu",
        )

        self.model.model.float()
        self.model.model.eval()

    def rerank(
        self,
        question: str,
        chunks: list[dict]
    ) -> list[dict]:

        if not chunks:
            return []

        pairs = [
            (question, chunk["text"])
            for chunk in chunks
        ]

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False
        )

        if not np.isfinite(scores).all():
            raise ValueError(
                "Cross-encoder produced invalid scores"
            )

        results = []

        for chunk, score in zip(chunks, scores):

            chunk = chunk.copy()

            chunk["retrieval_score"] = chunk["score"]

            chunk["score"] = float(score)

            results.append(chunk)

        results.sort(
            key=lambda chunk: chunk["score"],
            reverse=True
        )

        return results

if __name__ == "__main__":

    from src.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever(
        use_metadata=True
    )

    reranker = Reranker()

    question = input("Enter question: ")

    chunks = retriever.retrieve(
        question,
        top_k=20,
        candidate_k=20
    )

    print("\n--- BEFORE RERANKING ---")

    for rank, chunk in enumerate(
        chunks[:5], start=1
    ):
        print(
            rank,
            chunk["chunk_id"],
            chunk["score"]
        )

    reranked_chunks = reranker.rerank(
        question,
        chunks
    )

    print("\n--- AFTER RERANKING ---")

    for rank, chunk in enumerate(
        reranked_chunks[:5], start=1
    ):
        print(
            rank,
            chunk["chunk_id"],
            chunk["score"]
        )