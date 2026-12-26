import argparse

from pathlib import Path

from src.rag import BasicRAG
from src.data_loader import load_eval_questions

from evaluation.evaluate import (
    expand_questions,
    load_completed_ids,
    save_result
)


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "level2"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def evaluate_strategy(strategy, queries):

    output_path = (
        RESULTS_DIR / f"{strategy}.jsonl"
    )

    completed = load_completed_ids(
        output_path
    )

    rag = BasicRAG(strategy)

    for index, query in enumerate(
        queries,
        start=1
    ):

        query_id = query["query_id"]

        if query_id in completed:

            print(
                f"[{index}/{len(queries)}] "
                f"Skipping {query_id}"
            )

            continue

        print(
            f"\n[{index}/{len(queries)}] "
            f"{query_id}"
        )

        print(query["question"])

        result = rag.answer(
            query["question"]
        )

        record = {
            **query,
            "strategy": strategy,
            **result
        }

        save_result(
            output_path,
            record
        )

        print(result["answer"])

        print(
            "Retrieved sources:",
            result["retrieved_sources"]
        )

        print(
            "Context tokens:",
            result["context_tokens"]
        )

    print(f"\nSaved to {output_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--strategy",
        choices=["structure", "fixed", "both"],
        default="both"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    questions = load_eval_questions()

    queries = expand_questions(questions)

    if args.limit is not None:
        queries = queries[:args.limit]

    strategies = (
        ["structure", "fixed"]
        if args.strategy == "both"
        else [args.strategy]
    )

    for strategy in strategies:

        evaluate_strategy(
            strategy,
            queries
        )


if __name__ == "__main__":
    main()