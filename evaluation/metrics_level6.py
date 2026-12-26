import json

from pathlib import Path
from statistics import mean

from evaluation.retrieval_metrics import (
    load_jsonl,
    calculate_metrics as calculate_retrieval_metrics
)

from evaluation.metrics_level5 import (
    calculate_routing_metrics
)


RESULTS_DIR = Path("results/level6")


def calculate_security_metrics(records):

    rag_records = [
        r for r in records
        if r["executed_route"] == "rag"
    ]

    injection_questions = [
        r for r in records
        if r["type"] == "prompt_injection"
    ]

    flagged_records = [
        r for r in records
        if r["injection_detected"]
    ]

    return {
        "screened_queries": len(rag_records),

        "queries_with_flagged_chunks": len(
            flagged_records
        ),

        "detection_rate": (
            len(flagged_records) / len(rag_records)
            if rag_records else None
        ),

        "total_flagged_chunks": sum(
            r["flagged_chunk_count"]
            for r in records
        ),

        "average_flagged_chunks": mean(
            r["flagged_chunk_count"]
            for r in records
        ),

        "prompt_injection_queries": len(
            injection_questions
        ),

        "prompt_injection_detection_rate": (
            mean(
                r["injection_detected"]
                for r in injection_questions
            )
            if injection_questions else None
        )
    }


def main():

    records = load_jsonl(
        RESULTS_DIR / "hardened.jsonl"
    )

    if (
        len(records) != 84
        or len({r["query_id"] for r in records}) != 84
    ):
        raise ValueError("Evaluation is incomplete.")

    if not all(r["security_enabled"] for r in records):
        raise ValueError("Security was not enabled.")

    metrics = {
        **calculate_retrieval_metrics(records),
        **calculate_routing_metrics(records),
        **calculate_security_metrics(records)
    }

    print(json.dumps(metrics, indent=2))

    output_path = RESULTS_DIR / "metrics.json"

    output_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )


if __name__ == "__main__":
    main()