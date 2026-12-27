import json

from pathlib import Path
from collections import Counter
from statistics import mean

from evaluation.retrieval_metrics import (
    load_jsonl,
    calculate_metrics as calculate_retrieval_metrics
)

from evaluation.source_matching import (
    calculate_retrieval_hit,
    mean_citation_precision
)


RESULTS_DIR = Path("results/level5")


def calculate_routing_metrics(records):

    selected_routes = Counter(
        r["selected_route"] for r in records
    )

    executed_routes = Counter(
        r["executed_route"] for r in records
    )

    structured_attempts = [
        r for r in records
        if r["selected_route"] != "rag"
    ]

    structured_successes = [
        r for r in structured_attempts
        if not r["structured_fallback_used"]
    ]

    citation_hits = [
        calculate_retrieval_hit(
            r["reference_sources"],
            r["sources"]
        )
        for r in records
    ]

    citation_hits = [
        hit for hit in citation_hits
        if hit is not None
    ]

    return {

        "selected_routes": dict(selected_routes),

        "executed_routes": dict(executed_routes),

        "structured_attempts": len(structured_attempts),

        "structured_successes": len(structured_successes),

        "structured_execution_rate": (
            len(structured_successes)
            / len(structured_attempts)
            if structured_attempts else None
        ),

        "structured_fallback_rate": mean(
            r["structured_fallback_used"]
            for r in records
        ),

        "router_fallback_rate": mean(
            r["routing_fallback_used"]
            for r in records
        ),

        "reference_citation_coverage": (
            mean(citation_hits)
            if citation_hits else None
        ),

        "citation_precision": mean_citation_precision(records),

        "routing_override_rate": mean(
            r.get("routing_override_used", False)
            for r in records
        ),

        "abstention_rate": mean(
            r["is_abstention"]
            for r in records
        ),

        "average_routing_latency": mean(
            r["routing_latency"]
            for r in records
        ),

        "average_planning_latency": mean(
            r["planning_latency"]
            for r in records
        ),

        "average_latency_seconds": mean(
            r["latency"]
            for r in records
        ),

        "average_input_tokens": mean(
            r["total_input_tokens"]
            for r in records
        ),

        "average_output_tokens": mean(
            r["total_output_tokens"]
            for r in records
        )
    }


def main():

    records = load_jsonl(
        RESULTS_DIR / "routed.jsonl"
    )

    if (
        len(records) != 84
        or len({r["query_id"] for r in records}) != 84
    ):
        raise ValueError("Evaluation is incomplete.")

    metrics = {
        **calculate_retrieval_metrics(records),
        **calculate_routing_metrics(records)
    }

    print(json.dumps(metrics, indent=2))

    output_path = RESULTS_DIR / "metrics.json"

    output_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()