import argparse
from pathlib import Path

from src.routed_rag import RoutedRAG
from src.data_loader import load_eval_questions

from evaluation.evaluate import (
    expand_questions,
    load_completed_ids,
    save_result
)


RESULTS_DIR = Path("results/level6")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def evaluate(queries):

    output_path = RESULTS_DIR / "hardened.jsonl"

    completed_ids = load_completed_ids(output_path)

    system = RoutedRAG(use_security=True)

    for index, query in enumerate(queries, start=1):

        query_id = query["query_id"]

        if query_id in completed_ids:
            continue

        print(f"\n[{index}/{len(queries)}] {query_id}")
        print("Question:", query["question"])

        try:

            result = system.answer(query["question"])

            record = {
                **query,
                "strategy": "hardened",
                **result
            }

            save_result(output_path, record)

            print("Selected route:", result["selected_route"])
            print("Executed route:", result["executed_route"])
            print("Answer:", result["answer"])
            print("Sources:", result["sources"])
            print("Latency:", round(result["latency"], 2))

        except Exception as error:

            print(f"Failed at {query_id}: {error}")
            print("Run the same command to resume.")

            raise


def main():

    parser = argparse.ArgumentParser()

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

    evaluate(queries)


if __name__ == "__main__":
    main()