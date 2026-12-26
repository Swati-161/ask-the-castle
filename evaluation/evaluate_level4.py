import argparse
from pathlib import Path

from src.grounded_rag import GroundedRAG
from src.data_loader import load_eval_questions

from evaluation.evaluate import (
    expand_questions,
    load_completed_ids,
    save_result
)


RESULTS_DIR = Path("results/level4")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_strategy(strategy, queries):

    output_path = RESULTS_DIR / f"{strategy}.jsonl"

    completed_ids = load_completed_ids(output_path)

    rag = GroundedRAG(
        use_rewriting=(strategy == "grounded_rewritten")
    )

    for index, query in enumerate(queries, start=1):

        query_id = query["query_id"]

        if query_id in completed_ids:
            continue

        print(f"\n[{index}/{len(queries)}] {query_id}")
        print("Question:", query["question"])

        try:
            result = rag.answer(query["question"])

            record = {
                **query,
                "strategy": strategy,
                **result
            }

            save_result(output_path, record)

            print("Rewritten:", result["rewritten_query"])
            print("Answer:", result["answer"])
            print("Context tokens:", result["context_tokens"])
            print("Valid:", result["response_valid"])
            print("Latency:", round(result["latency"], 2))

        except Exception as error:

            print("Error:", error)
            print("Rerun the command to resume.")
            raise


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--strategy",
        choices=[
            "grounded",
            "grounded_rewritten",
            "both"
        ],
        default="both"
    )

    parser.add_argument("--limit", type=int)

    args = parser.parse_args()

    queries = expand_questions(load_eval_questions())

    if args.limit is not None:
        queries = queries[:args.limit]

    strategies = (
        ["grounded", "grounded_rewritten"]
        if args.strategy == "both"
        else [args.strategy]
    )

    for strategy in strategies:
        evaluate_strategy(strategy, queries)


if __name__ == "__main__":
    main()