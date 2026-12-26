import re
import numpy as np

from rank_bm25 import BM25Okapi
import json
from src.parser import PROCESSED_DIR


def load_chunks(strategy: str):
    path = PROCESSED_DIR / f"{strategy}_chunks.json"

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def tokenize(text: str) -> list[str]:

    return re.findall(
        r"[a-z0-9]+(?:-[a-z0-9]+)*",
        text.lower()
    )


class BM25Retriever:

    def __init__(self, strategy="structure"):

        self.chunks = load_chunks(strategy)

        self.tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_corpus
        )

    def retrieve(
        self,
        question: str,
        top_k: int = 10
    ) -> list[dict]:

        query_tokens = tokenize(question)

        scores = self.bm25.get_scores(
            query_tokens
        )

        ranked_indices = np.argsort(
            scores
        )[::-1]

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            chunk = self.chunks[index].copy()

            chunk["score"] = float(
                scores[index]
            )

            results.append(chunk)

            if len(results) >= top_k:
                break

        return results


if __name__ == "__main__":

    retriever = BM25Retriever()

    question = input("Enter your question: ")

    chunks = retriever.retrieve(
        question,
        top_k=5
    )

    for rank, chunk in enumerate(
        chunks, start=1
    ):

        print(f"\nRank: {rank}")
        print("Chunk ID:", chunk["chunk_id"])
        print("Score:", chunk["score"])
        print("Text:", chunk["text"])