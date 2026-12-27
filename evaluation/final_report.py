import json

from pathlib import Path
from statistics import mean

from evaluation.judge import load_jsonl
from evaluation.batch_judge import LEVEL_STRATEGIES

from evaluation.metrics import (
    calculate_metrics as calculate_answer_metrics
)

from evaluation.retrieval_metrics import (
    calculate_metrics as calculate_retrieval_metrics
)

from evaluation.metrics_level4 import (
    calculate_grounded_metrics
)

from evaluation.metrics_level5 import (
    calculate_routing_metrics
)

from evaluation.metrics_level6 import (
    calculate_security_metrics
)


RESULTS_DIR = Path("results")


def collect_metrics():

    results = {}

    for level, strategies in LEVEL_STRATEGIES.items():

        for strategy in strategies:

            directory = RESULTS_DIR / f"level{level}"

            records = load_jsonl(
                directory / f"{strategy}_judged.jsonl"
            )

            if (
                len(records) != 84
                or len({r["query_id"] for r in records}) != 84
            ):
                raise ValueError(
                    f"Incomplete evaluation: {strategy}"
                )

            # Answer metrics
            metrics = calculate_answer_metrics(records)

            # Retrieval metrics
            if level >= 2:

                metrics.update(
                    calculate_retrieval_metrics(records)
                )

            # Grounded generation metrics
            if level == 4:

                metrics.update(
                    calculate_grounded_metrics(records)
                )

            # Routing metrics
            if level >= 5:

                metrics.update(
                    calculate_routing_metrics(records)
                )

            # Security metrics
            if level == 6:

                # Use recovered security statistics
                raw_records = load_jsonl(
                    directory / f"{strategy}.jsonl"
                )

                metrics.update(
                    calculate_security_metrics(raw_records)
                )

            # Include all LLM calls in token usage
            metrics["average_input_tokens"] = mean(
                r.get(
                    "total_input_tokens",
                    r.get("input_tokens", 0)
                )
                for r in records
            )

            metrics["average_output_tokens"] = mean(
                r.get(
                    "total_output_tokens",
                    r.get("output_tokens", 0)
                )
                for r in records
            )

            name = f"L{level} - {strategy}"

            results[name] = metrics

    return results


def format_value(value, value_type):

    if value is None:
        return "N/A"

    if value_type == "percent":
        return f"{value:.2%}"

    if value_type == "integer":
        return str(value)

    return f"{value:.2f}"


def generate_summary_table(results):

    columns = [
        ("Answer accuracy", "answer_accuracy", "percent"),
        ("Source hit rate", "retrieval_hit_rate", "percent"),
        ("Original accuracy", "original_accuracy", "percent"),
        ("Variant accuracy", "variant_accuracy", "percent"),
        ("Robustness", "strict_robustness", "percent"),
        ("Citation coverage", "reference_citation_coverage", "percent"),
        ("Citation precision", "citation_precision", "percent"),
        ("Latency (s)", "average_latency_seconds", "number"),
        ("Context tokens", "average_context_tokens", "number"),
        ("Input tokens", "average_input_tokens", "number"),
        ("Output tokens", "average_output_tokens", "number")
    ]

    headers = [
        "Configuration",
        *[column[0] for column in columns]
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for name, metrics in results.items():

        values = [name]

        for _, key, value_type in columns:

            values.append(
                format_value(
                    metrics.get(key),
                    value_type
                )
            )

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


def generate_per_type_table(results, metric_key):

    question_types = sorted({
        question_type
        for metrics in results.values()
        for question_type in metrics.get(metric_key, {})
    })

    headers = [
        "Question type",
        *results.keys()
    ]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |"
    ]

    for question_type in question_types:

        values = [question_type]

        for metrics in results.values():

            value = metrics.get(
                metric_key, {}
            ).get(question_type)

            if isinstance(value, dict):
                value = value["accuracy"]

            values.append(
                format_value(value, "percent")
            )

        lines.append(
            "| " + " | ".join(values) + " |"
        )

    return "\n".join(lines)


def main():

    results = collect_metrics()

    summary = generate_summary_table(results)

    accuracy_table = generate_per_type_table(
        results,
        "per_type_accuracy"
    )

    retrieval_table = generate_per_type_table(
        results,
        "per_type_hit_rate"
    )

    report = (
        "# Final Evaluation\n\n"
        "## Overall Comparison\n\n"
        + summary
        + "\n\n## Per-Type Answer Accuracy\n\n"
        + accuracy_table
        + "\n\n## Per-Type Retrieval Hit Rate\n\n"
        + retrieval_table
    )

    (RESULTS_DIR / "final_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    (RESULTS_DIR / "final_report.md").write_text(
        report,
        encoding="utf-8"
    )

    print(report)


if __name__ == "__main__":
    main()