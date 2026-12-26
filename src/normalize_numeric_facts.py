import pandas as pd
from src.parser import PROCESSED_DIR


def normalize_numeric_facts():

    df = pd.read_json(
        PROCESSED_DIR / "numeric_facts.json"
    )

    for column in ["item", "event", "unit", "scope"]:

        df[column] = (
            df[column]
            .str.strip()
            .str.lower()
        )

    item_mapping = {
        "students": "student",
        "mandrake seedlings": "mandrake seedling",
        "lockdown level": "lockdown"
    }

    unit_mapping = {
        "hours": "hour",
        "minutes": "minute",
        "days": "day",
        "kilograms": "kg"
    }

    df["item"] = df["item"].replace(item_mapping)

    df["unit"] = df["unit"].replace(unit_mapping)

    # Exclude clearly non-quantitative identifiers
    identifier_pattern = (
        r"(?i)^(?:store cupboard|greenhouse|patch)"
        r"\s+\d+$"
        r"|^\d{4}\s+edition$"
        r"|^after\s+\d{1,2}:\d{2}$"
    )

    invalid_mask = df["evidence"].str.contains(
        identifier_pattern,
        regex=True,
        na=False
    )

    excluded = df[invalid_mask]

    df = df[~invalid_mask].copy()

    output_path = (
        PROCESSED_DIR / "normalized_numeric_facts.json"
    )

    df.to_json(
        output_path,
        orient="records",
        indent=2,
        force_ascii=False
    )

    print("Excluded facts:", len(excluded))

    print(excluded[["item", "quantity", "evidence"]])

    print("Remaining facts:", len(df))

    print("Saved to:", output_path)


if __name__ == "__main__":
    normalize_numeric_facts()