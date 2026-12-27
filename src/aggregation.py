import json
import pandas as pd

from src.parser import PROCESSED_DIR
from src.aggregation_planner import create_aggregation_plan

def load_logs() -> pd.DataFrame:

    with (PROCESSED_DIR / "records.json").open(
        "r", encoding="utf-8"
    ) as file:

        records = json.load(file)

    logs = []

    for record in records:

        metadata = record["metadata"]

        if metadata["document_type"] != "log":
            continue

        logs.append({
            "source_id": record["record_id"],
            "source": record["source"],
            "text": record["text"],
            **metadata
        })

    df = pd.DataFrame(logs)

    df["date"] = pd.to_datetime(df["date"])

    return df

def filter_logs(
    df: pd.DataFrame,
    term: str | None = None,
    author: str | None = None,
    tag: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None
) -> pd.DataFrame:

    filtered = df.copy()

    if term is not None:

        filtered = filtered[
            filtered["term"].str.lower() == term.lower()
        ]

    if author is not None:

        filtered = filtered[
            filtered["author"].str.contains(
                author,
                case=False,
                regex=False
            )
        ]

    if tag is not None:

        filtered = filtered[
            filtered["tags"].apply(
                lambda tags: tag.lower() in [
                    t.lower() for t in tags
                ]
            )
        ]

    if start_date is not None:

        filtered = filtered[
            filtered["date"] >= pd.Timestamp(start_date)
        ]

    if end_date is not None:

        filtered = filtered[
            filtered["date"] <= pd.Timestamp(end_date)
        ]

    return filtered

def get_available_tags(df: pd.DataFrame) -> list[str]:

    return sorted({
        tag.lower()
        for tags in df["tags"]
        for tag in tags
    })

def aggregate_logs(question, df, numeric_df):

    plan = create_aggregation_plan(
        question=question,
        available_tags=get_available_tags(df),
        available_items=sorted(numeric_df["item"].unique()),
        available_events=sorted(numeric_df["event"].unique()),
        available_units=sorted(numeric_df["unit"].unique())
    )

    unsupported = {
        "supported": False,
        "plan": plan
    }

    operation = plan["operation"]

    if operation == "unsupported":
        return unsupported

    try:

        if operation == "count":

            filtered = filter_logs(
                df,
                term=plan["term"],
                author=plan["author"],
                tag=plan["tag"],
                start_date=plan["start_date"],
                end_date=plan["end_date"]
            )

            count = len(filtered)

            matches = "; ".join(
                f"{row.date:%Y-%m-%d} ({row.source_id})"
                for row in filtered.sort_values("date").itertuples()
            )

            return {
                "supported": True,
                "answer": (
                    f"{count} matching log entries"
                    + (f": {matches}." if matches else ".")
                ),
                "sources": filtered["source_id"].unique().tolist(),
                "count": count,
                "plan": plan
            }

        elif operation == "sum":

            # Reject obviously non-additive measurements
            unsafe_units = {"%", "c", "level"}

            unsafe_events = {
                "stock", "stock check", "hold",
                "limit", "capped", "stocked",
                "strength", "core strength",
                "coverage", "temperature"
            }

            plan["unit"] = resolve_unit(numeric_df, plan)

            if (
                plan["unit"] is None
                or plan["unit"] in unsafe_units
                or plan["event"] in unsafe_events
            ):
                return unsupported

            filtered = filter_numeric_facts(
                numeric_df, plan
            )

            if filtered.empty:
                return unsupported

            total = round(
                float(filtered["quantity"].sum()), 6
            )

            return {
                "supported": True,
                "answer": f"{total:g} {plan['unit']}",
                "sources": filtered["source_id"].unique().tolist(),
                "total": total,
                "matched_facts": filtered[
                    ["source_id", "quantity", "evidence"]
                ].to_dict(orient="records"),
                "plan": plan
            }

    except (ValueError, TypeError):
        return unsupported

    return unsupported

def load_numeric_facts():

    df = pd.read_json(
        PROCESSED_DIR / "normalized_numeric_facts.json",
        convert_dates=False
    )

    df["date"] = pd.to_datetime(df["date"])

    return df

def resolve_unit(numeric_df, plan):
    """
    Return the unit actually recorded for the planned item and
    event. A planner unit that never occurs with them is replaced
    only when the data has a single unit to choose from.
    """

    units = set(numeric_df[
        (numeric_df["item"] == plan["item"])
        & (numeric_df["event"] == plan["event"])
    ]["unit"])

    if plan["unit"] in units:
        return plan["unit"]

    if len(units) == 1:
        unit = units.pop()
        plan.setdefault("plan_corrections", []).append(
            f"replaced unit={plan['unit']} with recorded unit={unit}"
        )
        return unit

    return None


def filter_numeric_facts(df, plan):

    filtered = filter_logs(
        df,
        term=plan["term"],
        author=plan["author"],
        tag=plan["tag"],
        start_date=plan["start_date"],
        end_date=plan["end_date"]
    )

    for column in ["item", "event", "unit", "scope"]:

        if plan[column] is not None:

            filtered = filtered[
                filtered[column] == plan[column]
            ]

    return filtered

if __name__ == "__main__":

    df = load_logs()

    numeric_df = load_numeric_facts()

    while True:

        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        result = aggregate_logs(
            question, df, numeric_df
        )

        print(json.dumps(result, indent=2))