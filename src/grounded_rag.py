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
from src.bm25_retriever import load_chunks
from src.policy_resolver import PolicyResolver, build_policy_note

CONTEXT_BUDGET = 800


class GroundedRAG:

    def __init__(
        self,
        use_rewriting=False,
        use_security=False,
        use_policy_resolution=False
    ):

        self.use_rewriting = use_rewriting
        self.use_security = use_security
        self.use_policy_resolution = use_policy_resolution

        self.retriever = HybridRetriever(
            use_metadata=True
        )

        self.reranker = Reranker()

        self.policy_resolver = PolicyResolver()

        self.chunks_by_id = {
            chunk["chunk_id"]: chunk
            for chunk in load_chunks("structure")
        }

    def policy_chunks(self, policies: list[dict]) -> list[dict]:
        """Current rule first, then superseded records, newest first."""

        chunks = []

        for policy in policies:

            for entry in [policy["current"], *policy["superseded"]]:

                chunk = self.chunks_by_id.get(entry["source_id"])

                if chunk is not None and chunk not in chunks:
                    chunks.append(chunk)

        return chunks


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

        # 5. Resolve rule conflicts by date in code
        policies = (
            self.policy_resolver.resolve(question)
            if self.use_policy_resolution
            else []
        )

        forced_chunks = self.policy_chunks(policies)

        if self.use_security:
            forced_chunks, _ = screen_chunks(forced_chunks)

        # Reserve room for the note, which lists every timeline
        # record; the final note only names chunks that fit.
        draft_note = build_policy_note(
            policies,
            {c["chunk_id"] for c in forced_chunks}
        )

        forced_ids = {chunk["chunk_id"] for chunk in forced_chunks}

        # 6. Context selection
        selected_chunks = select_chunks(
            forced_chunks + [
                chunk for chunk in ranked_chunks
                if chunk["chunk_id"] not in forced_ids
            ],
            token_budget=(
                CONTEXT_BUDGET
                - (count_tokens(draft_note) + 2 if draft_note else 0)
            )
        )

        policy_note = build_policy_note(
            policies,
            {
                source_id
                for chunk in selected_chunks
                for source_id in chunk["source_ids"]
            }
        )

        context = build_context(selected_chunks)

        if policy_note:
            context = f"{policy_note}\n\n{context}"

        retrieval_latency = (
            time.perf_counter() - retrieval_start
        )

        # 7. Grounded generation
        result = generate_grounded_answer(
            question,
            context,
            selected_chunks
        )

        # 8. Collect retrieved source IDs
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
            "policy_note": policy_note,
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