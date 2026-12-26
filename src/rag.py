import time

from src.retriever import (
    SemanticRetriever,
    build_context
)

from src.chunker import count_tokens

from src.baseline import full_context_baseline


class BasicRAG:

    def __init__(self, strategy: str):

        self.retriever = SemanticRetriever(
            strategy
        )


    def answer(self, question: str):

        start_time = time.perf_counter()

        chunks = self.retriever.retrieve(
            question
        )

        context = build_context(chunks)

        retrieval_latency = (
            time.perf_counter() - start_time
        )

        response = full_context_baseline(
            question,
            context
        )

        total_latency = (
            time.perf_counter() - start_time
        )

        retrieved_sources = sorted({
            source_id
            for chunk in chunks
            for source_id in chunk["source_ids"]
        })

        return {
            "answer": response.answer,
            "latency": total_latency,
            "retrieval_latency": retrieval_latency,
            "generation_latency": response.latency,
            "input_tokens": response.input_tokens,
            "output_tokens": response.output_tokens,
            "context_tokens": count_tokens(context),
            "retrieved_sources": retrieved_sources,
            "retrieved_chunks": [
                chunk["chunk_id"]
                for chunk in chunks
            ],
            "retrieved_context": context
        }


if __name__ == "__main__":

    question = input("Enter your question: ")

    for strategy in ["structure", "fixed"]:

        rag = BasicRAG(strategy)

        result = rag.answer(question)

        print(f"\n--- {strategy.upper()} RAG ---")

        print(result["answer"])

        print(
            f"\nSources: "
            f"{result['retrieved_sources']}"
        )

        print(
            f"Context tokens: "
            f"{result['context_tokens']}"
        )

        print(
            f"Retrieval latency: "
            f"{result['retrieval_latency']:.2f}s"
        )

        print(
            f"Generation latency: "
            f"{result['generation_latency']:.2f}s"
        )

        print(
            f"Total latency: "
            f"{result['latency']:.2f}s"
        )