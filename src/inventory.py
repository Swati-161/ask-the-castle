import json
import pandas as pd

from src.parser import DATA_DIR
from src.inventory_planner import create_inventory_plan


def load_inventory():

    return pd.read_csv(DATA_DIR / "inventory.csv")


def filter_inventory(df, plan):

    filtered = df.copy()

    for column in ["item_id", "category", "location"]:

        value = plan[column]

        if value is not None:

            filtered = filtered[
                filtered[column] == value
            ]

    return filtered


def lookup_inventory(question, df):

    plan = create_inventory_plan(question, df)

    unsupported = {
        "supported": False,
        "plan": plan
    }

    if plan["operation"] == "unsupported":
        return unsupported

    filtered = filter_inventory(df, plan)

    if filtered.empty:
        return unsupported

    fields = list(dict.fromkeys([
        "item",
        *plan["fields"]
    ]))

    if "quantity" in fields and "unit" not in fields:
        fields.append("unit")

    records = filtered[fields].to_dict(
        orient="records"
    )

    answer_lines = []

    for record in records:

        item = record["item"]

        details = ", ".join(
            f"{field}: {value}"
            for field, value in record.items()
            if field != "item"
        )

        answer_lines.append(f"{item}: {details}")

    sources = [
        f"inventory.csv#{item_id}"
        for item_id in filtered["item_id"]
    ]

    return {
        "supported": True,
        "answer": "\n".join(answer_lines),
        "sources": sources,
        "matched_records": records,
        "plan": plan
    }


if __name__ == "__main__":

    df = load_inventory()

    while True:

        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        result = lookup_inventory(question, df)

        print(json.dumps(result, indent=2))