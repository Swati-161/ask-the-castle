
import argparse
import json

from pathlib import Path
from dataclasses import asdict

from src.data_loader import (
    load_documents,
    load_eval_questions
)

from src.baseline import (
    full_context_baseline,
    no_context_baseline
)


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "level1"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def expand_questions(questions):

    expanded = []

    for item in questions:

        all_queries = [
            item["question"],
            *item["variants"]
        ]

        for index, query in enumerate(all_queries):

            expanded.append({
                "query_id": f"{item['id']}_v{index}",
                "question_id": item["id"],
                "variant": index,
                "question": query,
                "reference_answer": item["answer"],
                "reference_sources": item["sources"],
                "type": item["type"]
            })

    return expanded


def load_completed_ids(output_path):

    completed = set()

    if not output_path.exists():
        return completed

    with open(output_path, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                record = json.loads(line)
                completed.add(record["query_id"])

    return completed


def save_result(output_path, result):

    with open(output_path, "a", encoding="utf-8") as file:

        file.write(
            json.dumps(result, ensure_ascii=False) + "\n"
        )


def evaluate_baseline(
    baseline_name,
    queries,
    documents=None
):

    output_path = RESULTS_DIR / f"{baseline_name}.jsonl"

    completed = load_completed_ids(output_path)

    total = len(queries)

    for index, query in enumerate(queries, start=1):

        query_id = query["query_id"]

        if query_id in completed:

            print(f"[{index}/{total}] Skipping {query_id}")
            continue

        print(f"\n[{index}/{total}] {query_id}")
        print(query["question"])

        try:

            if baseline_name == "full_context":

                response = full_context_baseline(
                    query["question"],
                    documents
                )

            elif baseline_name == "no_context":

                response = no_context_baseline(
                    query["question"]
                )

            else:
                raise ValueError("Unknown baseline")

            result = {
                **query,
                "baseline": baseline_name,
                **asdict(response)
            }

            save_result(output_path, result)

            print(f"Answer: {response.answer}")
            print(f"Latency: {response.latency:.2f}s")

        except Exception as error:

            print(f"Failed: {error}")
            print("Run the script again to resume.")
            raise

    print(f"\nResults saved to {output_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--baseline",
        choices=["full_context", "no_context", "both"],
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

    print(f"Total queries: {len(queries)}")

    if args.baseline in ["full_context", "both"]:

        documents = load_documents()

        evaluate_baseline(
            "full_context",
            queries,
            documents
        )

    if args.baseline in ["no_context", "both"]:

        evaluate_baseline(
            "no_context",
            queries
        )


if __name__ == "__main__":
    main()
