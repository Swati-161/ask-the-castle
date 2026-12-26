
import json

from pathlib import Path
from collections import defaultdict
from statistics import mean


RESULTS_DIR = (
    Path(__file__).resolve().parent.parent
    / "results"
    / "level1"
)


def load_jsonl(path):

    with open(path, "r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def calculate_accuracy(records):

    if not records:
        return None

    return sum(
        record["answer_correct"]
        for record in records
    ) / len(records)


def calculate_metrics(records):

    if not records:
        raise ValueError("No judged records available")

    original_questions = [
        record
        for record in records
        if record["variant"] == 0
    ]

    variant_questions = [
        record
        for record in records
        if record["variant"] != 0
    ]


    # Group by question type
    type_groups = defaultdict(list)

    for record in records:

        type_groups[record["type"]].append(record)

    per_type_accuracy = {
        question_type: {
            "accuracy": calculate_accuracy(group),
            "count": len(group)
        }
        for question_type, group in type_groups.items()
    }

    # Group originals and their variants
    question_groups = defaultdict(list)

    for record in records:

        question_groups[
            record["question_id"]
        ].append(record)

    complete_groups = [
        group
        for group in question_groups.values()
        if len(group) == 3
        and {r["variant"] for r in group} == {0, 1, 2}
    ]

    strict_robustness = None

    if complete_groups:

        robust_groups = sum(
            all(
                record["answer_correct"]
                for record in group
            )
            for group in complete_groups
        )

        strict_robustness = (
            robust_groups / len(complete_groups)
        )

    return {
        "total_queries": len(records),

        "answer_accuracy": calculate_accuracy(records),

        "original_accuracy": calculate_accuracy(
            original_questions
        ),

        "variant_accuracy": calculate_accuracy(
            variant_questions
        ),

        "strict_robustness": strict_robustness,

        "complete_question_groups": len(complete_groups),

        "average_latency_seconds": mean(
            record["latency"]
            for record in records
        ),

        "average_input_tokens": mean(
            record.get(
                "total_input_tokens",
                record.get("input_tokens", 0)
            )
            for record in records
        ),

        "average_output_tokens": mean(
            record.get(
                "total_output_tokens",
                record.get("output_tokens", 0)
            )
            for record in records
        ),

        "retrieval_hit_rate": None,

        "per_type_accuracy": per_type_accuracy
    }

def generate_comparison_table(all_metrics):

    metric_rows = [
        ("Total queries", "total_queries", "int"),
        ("Answer accuracy", "answer_accuracy", "percent"),
        ("Original accuracy", "original_accuracy", "percent"),
        ("Variant accuracy", "variant_accuracy", "percent"),
        ("Strict robustness", "strict_robustness", "percent"),
        ("Average latency (s)", "average_latency_seconds", "float"),
        ("Average input tokens", "average_input_tokens", "float"),
        ("Average output tokens", "average_output_tokens", "float"),
        ("Retrieval hit rate", "retrieval_hit_rate", "percent")
    ]

    def format_value(value, value_type):

        if value is None:
            return "N/A"

        if value_type == "percent":
            return f"{value * 100:.2f}%"

        if value_type == "int":
            return str(value)

        return f"{value:.2f}"

    lines = [
        "| Metric | No Context | Full Context |",
        "|---|---:|---:|"
    ]

    for label, key, value_type in metric_rows:

        no_context = all_metrics.get(
            "no_context", {}
        ).get(key)

        full_context = all_metrics.get(
            "full_context", {}
        ).get(key)

        lines.append(
            f"| {label} | "
            f"{format_value(no_context, value_type)} | "
            f"{format_value(full_context, value_type)} |"
        )

    return "\n".join(lines)

def main():

    all_metrics = {}

    for baseline in ["full_context", "no_context"]:

        path = (
            RESULTS_DIR / f"{baseline}_judged.jsonl"
        )

        if not path.exists():
            print(f"Missing results: {path}")
            continue

        records = load_jsonl(path)

        if not records:
            continue

        metrics = calculate_metrics(records)

        all_metrics[baseline] = metrics

        print(f"\n--- {baseline.upper()} ---")

        print(json.dumps(metrics, indent=4))

    output_path = RESULTS_DIR / "metrics.json"

    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(all_metrics, file, indent=4)

    print(f"\nMetrics saved to {output_path}")

    table = generate_comparison_table(all_metrics)

    print("\n--- BASELINE COMPARISON ---\n")
    print(table)

    table_path = RESULTS_DIR / "comparison.md"

    table_path.write_text(table, encoding="utf-8")

    print(f"\nComparison table saved to {table_path}")

if __name__ == "__main__":
    main()
