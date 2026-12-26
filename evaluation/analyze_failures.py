import json
from pathlib import Path

from evaluation.judge import load_jsonl
from evaluation.source_matching import normalize_source


CASES = [
    (6, "hardened", "q18_v0", "Retrieval failure"),
    (4, "grounded", "q03_v0", "Generation failure"),
    (6, "hardened", "q28_v1", "Planning failure")
]


def inspect_failure(level, strategy, query_id, failure_type):

    path = (
        Path("results")
        / f"level{level}"
        / f"{strategy}_judged.jsonl"
    )

    records = load_jsonl(path)

    record = next(
        r for r in records
        if r["query_id"] == query_id
    )

    expected = {
        normalize_source(s)
        for s in record["reference_sources"]
    }

    retrieved = {
        normalize_source(s)
        for s in record.get("retrieved_sources", [])
    }

    print("\n" + "=" * 70)
    print(failure_type)
    print(f"Level: {level}")
    print(f"Query ID: {query_id}")

    print("\nQuestion:", record["question"])
    print("\nExpected answer:", record["reference_answer"])
    print("\nGenerated answer:", record["answer"])

    print("\nAnswer correct:", record["answer_correct"])
    print("\nJudge reason:", record["reason"])

    print("\nExpected sources:", sorted(expected))
    print("\nRetrieved sources:", sorted(retrieved))
    print("\nMissing sources:", sorted(expected - retrieved))

    print("\nCited sources:", record.get("sources"))

    print("\nEvidence summary:")
    print(record.get("evidence_summary"))

    print("\nRetrieved context:")
    print(record.get("retrieved_context"))

    print("\nSelected route:", record.get("selected_route"))
    print("Executed route:", record.get("executed_route"))

    print("\nStructured execution:")
    print(json.dumps(
        record.get("structured_result"),
        indent=2
    ))


def main():

    for case in CASES:
        inspect_failure(*case)


if __name__ == "__main__":
    main()