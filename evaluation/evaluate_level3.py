from pathlib import Path
from dataclasses import asdict

from src.baseline import full_context_baseline

from evaluation.evaluate import (
    load_completed_ids,
    save_result
)

from evaluation.retrieval_metrics import load_jsonl


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results" / "level3"
)

STRATEGY = "hybrid_reranked"


def evaluate_generation():

    input_path = (
        RESULTS_DIR / f"{STRATEGY}_retrieval.jsonl"
    )

    output_path = (
        RESULTS_DIR / f"{STRATEGY}.jsonl"
    )

    records = load_jsonl(input_path)

    if not records:
        raise ValueError("No retrieval results found")

    completed_ids = load_completed_ids(output_path)

    for index, record in enumerate(records, start=1):

        if record["query_id"] in completed_ids:
            continue

        response = full_context_baseline(
            record["question"],
            record["retrieved_context"]
        )

        result = {
            **record,
            **asdict(response),
            "generation_latency": response.latency,
            "latency": (
                record["retrieval_latency"]
                + response.latency
            )
        }

        save_result(output_path, result)

        print(
            f"[{index}/{len(records)}] "
            f"{record['query_id']}"
        )

        print("Answer:", response.answer)
        print("Latency:", result["latency"])


if __name__ == "__main__":
    evaluate_generation()