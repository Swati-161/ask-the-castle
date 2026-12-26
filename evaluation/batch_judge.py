import argparse
from pathlib import Path

from evaluation.judge import judge_batch, load_jsonl

from evaluation.evaluate import (
    load_completed_ids,
    save_result
)


LEVEL_STRATEGIES = {
    1: ["full_context", "no_context"],
    2: ["structure", "fixed"],
    3: ["hybrid_reranked"],
    4: ["grounded", "grounded_rewritten"],
    5: ["routed"],
    6: ["hardened"]
}


def judge_strategy(level, strategy, batch_size):

    results_dir = Path(f"results/level{level}")

    input_path = results_dir / f"{strategy}.jsonl"

    output_path = results_dir / f"{strategy}_judged.jsonl"

    records = load_jsonl(input_path)

    if not records:
        raise ValueError(f"No records found: {input_path}")

    completed_ids = load_completed_ids(output_path)

    pending = [
        record for record in records
        if record["query_id"] not in completed_ids
    ]

    print(f"\n--- Level {level}: {strategy} ---")
    print("Total:", len(records))
    print("Already judged:", len(completed_ids))
    print("Pending:", len(pending))

    for i in range(0, len(pending), batch_size):

        batch = pending[i:i + batch_size]

        try:

            verdicts = judge_batch(batch)

            verdict_map = {
                verdict["query_id"]: verdict
                for verdict in verdicts
            }

            for record in batch:

                verdict = verdict_map[record["query_id"]]

                result = {
                    **record,
                    **verdict
                }

                save_result(output_path, result)

                print(
                    record["query_id"],
                    verdict["answer_correct"]
                )

            print(
                f"Progress: "
                f"{min(i + batch_size, len(pending))}"
                f"/{len(pending)} pending answers"
            )

        except Exception as error:

            print("Error:", error)
            print("Rerun the command to resume.")
            raise


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--level",
        choices=["1", "2", "3", "4", "5", "6", "all"],
        default="all"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    levels = (
        list(LEVEL_STRATEGIES)
        if args.level == "all"
        else [int(args.level)]
    )

    for level in levels:

        for strategy in LEVEL_STRATEGIES[level]:

            judge_strategy(
                level,
                strategy,
                args.batch_size
            )


if __name__ == "__main__":
    main()