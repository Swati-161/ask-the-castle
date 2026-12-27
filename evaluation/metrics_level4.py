import json
from pathlib import Path
from statistics import mean

from evaluation.retrieval_metrics import (
    load_jsonl,
    calculate_metrics as calculate_retrieval_metrics
)

from evaluation.source_matching import (
    calculate_retrieval_hit,
    mean_citation_precision
)


RESULTS_DIR = Path("results/level4")


def calculate_grounded_metrics(records):

    citation_hits = []

    for record in records:

        hit = calculate_retrieval_hit(
            record["reference_sources"],
            record["sources"]
        )

        if hit is not None:
            citation_hits.append(hit)

    answered_records = [
        r for r in records
        if not r["is_abstention"]
    ]

    return {
        "citation_validity": mean(
            r["citations_valid"] for r in records
        ),

        "reference_citation_coverage": (
            mean(citation_hits)
            if citation_hits else None
        ),

        "citation_precision": mean_citation_precision(records),

        "answered_citation_validity": (
            mean(r["citations_valid"] for r in answered_records)
            if answered_records else None
        ),

        "response_validity": mean(
            r["response_valid"] for r in records
        ),

        "abstention_rate": mean(
            r["is_abstention"] for r in records
        ),

        "fallback_rate": mean(
            r["fallback_used"] for r in records
        ),

        "retry_rate": mean(
            r["attempts"] > 1 for r in records
        ),

        "query_rewrite_rate": mean(
            r["original_query"] != r["rewritten_query"]
            for r in records
        ),

        "average_rewrite_latency": mean(
            r["rewrite_latency"] for r in records
        ),

        "average_generation_latency": mean(
            r["generation_latency"] for r in records
        ),

        "average_latency_seconds": mean(
            r["latency"] for r in records
        ),

        "average_input_tokens": mean(
            r["total_input_tokens"] for r in records
        ),

        "average_output_tokens": mean(
            r["total_output_tokens"] for r in records
        )
    }


def main():

    all_metrics = {}

    for strategy in ["grounded", "grounded_rewritten"]:

        records = load_jsonl(
            RESULTS_DIR / f"{strategy}.jsonl"
        )

        if (
            len(records) != 84
            or len({r["query_id"] for r in records}) != 84
        ):
            raise ValueError(
                f"Incomplete or duplicate results for {strategy}"
            )

        retrieval_metrics = calculate_retrieval_metrics(
            records
        )

        grounded_metrics = calculate_grounded_metrics(
            records
        )

        metrics = {
            **retrieval_metrics,
            **grounded_metrics
        }

        all_metrics[strategy] = metrics

        print(f"\n--- {strategy.upper()} ---")
        print(json.dumps(metrics, indent=2))

    with (RESULTS_DIR / "metrics.json").open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(all_metrics, file, indent=2)


if __name__ == "__main__":
    main()