import json
import random

from pathlib import Path
from evaluation.judge import load_jsonl
from evaluation.batch_judge import LEVEL_STRATEGIES


def main():

    records = []

    for level, strategies in LEVEL_STRATEGIES.items():

        for strategy in strategies:

            path = (
                Path(f"results/level{level}")
                / f"{strategy}_judged.jsonl"
            )

            judged = load_jsonl(path)

            if (
                len(judged) != 84
                or len({r["query_id"] for r in judged}) != 84
            ):
                raise ValueError(
                    f"Incomplete judging: {path}"
                )

            for record in judged:

                records.append({
                    **record,
                    "level": level,
                    "configuration": strategy
                })

    random.seed(42)

    samples = random.sample(records, 10)

    reviews = []

    for index, record in enumerate(samples, 1):

        print("\n" + "=" * 60)
        print(f"Review {index}/10")

        print("Level:", record["level"])
        print("Configuration:", record["configuration"])
        print("Query ID:", record["query_id"])

        print("\nQuestion:", record["question"])
        print("\nReference:", record["reference_answer"])
        print("\nGenerated answer:", record["answer"])

        # Obtain human verdict before showing judge verdict
        while True:

            verdict = input(
                "\nIs the answer correct? (y/n): "
            ).strip().lower()

            if verdict in ["y", "n"]:
                break

        human_correct = verdict == "y"

        judge_correct = record["answer_correct"]

        agreement = human_correct == judge_correct

        print("\nLLM verdict:", judge_correct)
        print("LLM reason:", record["reason"])
        print("Agreement:", agreement)

        reviews.append({
            **record,
            "human_correct": human_correct,
            "agreement": agreement
        })

    agreements = sum(
        r["agreement"] for r in reviews
    )

    report = {
        "sample_size": len(reviews),
        "agreements": agreements,
        "disagreements": len(reviews) - agreements,
        "agreement_rate": agreements / len(reviews),
        "reviews": reviews
    }

    output_path = Path("results/manual_review.json")

    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nHuman–LLM agreement:",
          f"{report['agreement_rate']:.2%}")

    print("Saved to:", output_path)


if __name__ == "__main__":
    main()