import time

from src.query_rewriter import rewrite_query
from src.hybrid_retriever import (
    HybridRetriever,
    reciprocal_rank_fusion
)
from src.reranker import Reranker
from src.context_builder import select_chunks
from src.retriever import build_context, count_tokens
from src.grounded_generator import generate_grounded_answer
from src.security import screen_chunks

class GroundedRAG:

    def __init__(
        self,
        use_rewriting=False,
        use_security=False
    ):

        self.use_rewriting = use_rewriting
        self.use_security = use_security

        self.retriever = HybridRetriever(
            use_metadata=True
        )

        self.reranker = Reranker()


    def answer(self, question: str) -> dict:

        start = time.perf_counter()

        rewrite_result = {
            "original_query": question,
            "rewritten_query": question,
            "rewrite_latency": 0,
            "rewrite_input_tokens": 0,
            "rewrite_output_tokens": 0
        }

        # 1. Query rewriting
        if self.use_rewriting:
            rewrite_result = rewrite_query(question)

        rewritten = rewrite_result["rewritten_query"]

        retrieval_start = time.perf_counter()

        # 2. Retrieve using original query
        original_chunks = self.retriever.retrieve(
            question,
            top_k=60,
            candidate_k=20
        )

        # 3. Retrieve using rewritten query
        if rewritten != question:

            rewritten_chunks = self.retriever.retrieve(
                rewritten,
                top_k=60,
                candidate_k=20
            )

            candidates = reciprocal_rank_fusion([
                original_chunks,
                rewritten_chunks
            ])

        else:
            candidates = original_chunks

        # 4. Reranking using original question
        ranked_chunks = self.reranker.rerank(
            question,
            candidates
        )
        flagged_chunks = []

        if self.use_security:

            ranked_chunks, flagged_chunks = screen_chunks(
                ranked_chunks
            )

        # 5. Context selection
        selected_chunks = select_chunks(
            ranked_chunks,
            token_budget=800
        )

        context = build_context(selected_chunks)

        retrieval_latency = (
            time.perf_counter() - retrieval_start
        )

        # 6. Grounded generation
        result = generate_grounded_answer(
            question,
            context,
            selected_chunks
        )

        # 7. Collect retrieved source IDs
        retrieved_sources = sorted({
            source_id
            for chunk in selected_chunks
            for source_id in chunk["source_ids"]
        })

        return {
            **result,
            **rewrite_result,
            "latency": time.perf_counter() - start,
            "retrieval_latency": retrieval_latency,
            "context_tokens": count_tokens(context),
            "retrieved_sources": retrieved_sources,
            "retrieved_chunks": [
                chunk["chunk_id"]
                for chunk in selected_chunks
            ],
            "retrieved_context": context,
            "total_input_tokens": (
                result["input_tokens"]
                + rewrite_result["rewrite_input_tokens"]
            ),
            "total_output_tokens": (
                result["output_tokens"]
                + rewrite_result["rewrite_output_tokens"]
            ),
            "security_enabled": self.use_security,
            "injection_detected": bool(flagged_chunks),
            "flagged_chunks": flagged_chunks,
            "flagged_chunk_count": len(flagged_chunks),
        }


if __name__ == "__main__":
    import json

    rag = GroundedRAG(use_rewriting=True)

    while True:

        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        result = rag.answer(question)

        print(json.dumps(result, indent=2))