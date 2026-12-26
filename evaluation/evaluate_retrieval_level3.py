import json
import time
import argparse

from src.hybrid_retriever import HybridRetriever
from pathlib import Path
from src.reranker import Reranker

from src.bm25_retriever import BM25Retriever
from src.context_builder import select_chunks
from src.data_loader import load_eval_questions
from src.retriever import build_context
from src.chunker import count_tokens

from evaluation.evaluate import expand_questions
from evaluation.retrieval_metrics import calculate_metrics


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "level3"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_retrieval(strategy):

    if strategy == "bm25":
        retriever = BM25Retriever()

    elif strategy == "hybrid":
        retriever = HybridRetriever()

    elif strategy == "hybrid_metadata":
        retriever = HybridRetriever(
            use_metadata=True
        )

    elif strategy == "hybrid_reranked":
        retriever = HybridRetriever(use_metadata=True)
        reranker = Reranker()

    else:
        raise ValueError("Unknown retrieval strategy")

    questions = load_eval_questions()
    queries = expand_questions(questions)

    results = []

    for index, query in enumerate(queries, start=1):

        start_time = time.perf_counter()

        if strategy == "bm25":
            ranked_chunks = retriever.retrieve(
                query["question"],
                top_k=len(retriever.chunks)
            )

        else:
            ranked_chunks = retriever.retrieve(
                query["question"],
                top_k=60,
                candidate_k=20
            )

            if strategy == "hybrid_reranked":
                ranked_chunks = reranker.rerank(
                    query["question"],
                    ranked_chunks
                )

        selected_chunks = select_chunks(
            ranked_chunks,
            token_budget=800
        )

        context = build_context(selected_chunks)

        retrieval_latency = (
            time.perf_counter() - start_time
        )

        retrieved_sources = sorted({
            source_id
            for chunk in selected_chunks
            for source_id in chunk["source_ids"]
        })

        record = {
            **query,
            "strategy": strategy,
            "retrieved_sources": retrieved_sources,
            "retrieved_chunks": [
                chunk["chunk_id"]
                for chunk in selected_chunks
            ],
            "retrieved_context": context,
            "context_tokens": count_tokens(context),
            "retrieval_latency": retrieval_latency
        }

        results.append(record)

        print(
            f"[{index}/{len(queries)}] "
            f"{query['query_id']} | "
            f"Chunks: {len(selected_chunks)} | "
            f"Tokens: {record['context_tokens']}"
        )

    return results

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
    "--strategy",
    choices=[
        "bm25",
        "hybrid",
        "hybrid_metadata",
        "hybrid_reranked",
        "both"
    ],
    default="both"
)
    args = parser.parse_args()

    strategies = (
    ["bm25", "hybrid", "hybrid_metadata", "hybrid_reranked"]
    if args.strategy == "both"
    else [args.strategy]
)

    for strategy in strategies:

        results = evaluate_retrieval(strategy)

        output_path = (
            RESULTS_DIR / f"{strategy}_retrieval.jsonl"
        )

        with output_path.open(
            "w", encoding="utf-8"
        ) as file:

            for record in results:

                file.write(
                    json.dumps(record, ensure_ascii=False)
                    + "\n"
                )

        metrics = calculate_metrics(results)

        metrics_path = (
            RESULTS_DIR / f"{strategy}_metrics.json"
        )

        with metrics_path.open(
            "w", encoding="utf-8"
        ) as file:

            json.dump(metrics, file, indent=2)

        print(f"\n--- {strategy.upper()} Retrieval Metrics ---")

        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()