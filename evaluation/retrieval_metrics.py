import json

from collections import defaultdict
from statistics import mean
from pathlib import Path

from evaluation.source_matching import (
    calculate_retrieval_hit
)


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "level2"
)


def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def calculate_hit_rate(hits):

    valid_hits = [
        hit
        for hit in hits
        if hit is not None
    ]

    if not valid_hits:
        return None

    return sum(valid_hits) / len(valid_hits)


def calculate_metrics(records):

    hits = []

    type_groups = defaultdict(list)

    original_hits = []

    variant_hits = []

    for record in records:

        hit = calculate_retrieval_hit(
            record["reference_sources"],
            record["retrieved_sources"]
        )

        hits.append(hit)

        type_groups[record["type"]].append(hit)

        if record["variant"] == 0:
            original_hits.append(hit)
        else:
            variant_hits.append(hit)

    return {
        "total_queries": len(records),

        "eligible_queries": sum(
            hit is not None
            for hit in hits
        ),

        "successful_retrievals": sum(
            hit is True
            for hit in hits
        ),

        "retrieval_hit_rate":
            calculate_hit_rate(hits),

        "original_hit_rate":
            calculate_hit_rate(original_hits),

        "variant_hit_rate":
            calculate_hit_rate(variant_hits),

        "average_context_tokens": mean(
            record["context_tokens"]
            for record in records
        ),

        "average_retrieval_latency": mean(
            record["retrieval_latency"]
            for record in records
        ),

        "per_type_hit_rate": {
            question_type: calculate_hit_rate(group)
            for question_type, group
            in type_groups.items()
        }
    }


def main():

    all_metrics = {}

    for strategy in ["structure", "fixed"]:

        path = RESULTS_DIR / f"{strategy}.jsonl"

        records = load_jsonl(path)

        metrics = calculate_metrics(records)

        all_metrics[strategy] = metrics

        print(f"\n--- {strategy.upper()} ---")

        print(json.dumps(metrics, indent=4))

    output_path = (
        RESULTS_DIR / "retrieval_metrics.json"
    )

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            all_metrics,
            file,
            indent=4
        )


if __name__ == "__main__":
    main()