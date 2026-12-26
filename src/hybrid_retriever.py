from src.vector_store import semantic_search
from src.bm25_retriever import BM25Retriever
from src.metadata_filter import extract_metadata_filter

def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60
) -> list[dict]:

    fused_scores = {}
    chunk_mapping = {}

    for ranked_chunks in ranked_lists:

        for rank, chunk in enumerate(
            ranked_chunks, start=1
        ):

            chunk_id = chunk["chunk_id"]

            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0.0

            fused_scores[chunk_id] += 1 / (k + rank)

            chunk_mapping[chunk_id] = chunk

    ranked_ids = sorted(
        fused_scores,
        key=fused_scores.get,
        reverse=True
    )

    results = []

    for chunk_id in ranked_ids:

        chunk = chunk_mapping[chunk_id].copy()

        chunk["score"] = fused_scores[chunk_id]

        results.append(chunk)

    return results


# class HybridRetriever:

    def __init__(self):

        self.bm25 = BM25Retriever()

    def retrieve(
        self,
        question: str,
        top_k: int = 10,
        candidate_k: int = 20
    ) -> list[dict]:

        semantic_chunks = semantic_search(
            question,
            top_k=candidate_k
        )

        bm25_chunks = self.bm25.retrieve(
            question,
            top_k=candidate_k
        )

        fused_chunks = reciprocal_rank_fusion(
            [semantic_chunks, bm25_chunks]
        )

        return fused_chunks[:top_k]

class HybridRetriever:

    def __init__(self, use_metadata=False):

        self.bm25 = BM25Retriever()
        self.use_metadata = use_metadata

    def retrieve(
        self,
        question: str,
        top_k: int = 10,
        candidate_k: int = 20
    ) -> list[dict]:

        semantic_chunks = semantic_search(
            question,
            top_k=candidate_k
        )

        bm25_chunks = self.bm25.retrieve(
            question,
            top_k=candidate_k
        )

        ranked_lists = [
            semantic_chunks,
            bm25_chunks
        ]

        if self.use_metadata:

            where = extract_metadata_filter(question)

            if where is not None:

                filtered_chunks = semantic_search(
                    question,
                    top_k=candidate_k,
                    where=where
                )

                ranked_lists.append(filtered_chunks)

        fused_chunks = reciprocal_rank_fusion(
            ranked_lists
        )

        return fused_chunks[:top_k]
    
if __name__ == "__main__":

    retriever = HybridRetriever()

    question = input("Enter your question: ")

    chunks = retriever.retrieve(
        question,
        top_k=5
    )

    for rank, chunk in enumerate(chunks, start=1):

        print(f"\nRank: {rank}")
        print("Chunk ID:", chunk["chunk_id"])
        print("RRF Score:", chunk["score"])
        print("Text:", chunk["text"])