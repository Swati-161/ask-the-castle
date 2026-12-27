import re
import json

from src.parser import PROCESSED_DIR


def load_inventory_mapping():

    path = PROCESSED_DIR / "records.json"

    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    mapping = {}

    for record in records:

        if record["source"] != "inventory.csv":
            continue

        fields = record["metadata"]["fields"]

        inventory_ids = [
            value.strip()
            for value in fields.values()
            if isinstance(value, str)
            and re.fullmatch(r"INV-\d+", value.strip())
        ]

        if len(inventory_ids) != 1:
            raise ValueError(
                f"Invalid inventory ID: {record['record_id']}"
            )

        mapping[record["record_id"]] = (
            f"inventory.csv#{inventory_ids[0]}"
        )

    return mapping


INVENTORY_MAPPING = load_inventory_mapping()


def normalize_source(source: str) -> str:

    source = source.strip()

    if source in INVENTORY_MAPPING:
        return INVENTORY_MAPPING[source]

    if "#" not in source:
        return source

    filename, identifier = source.split("#", 1)

    if filename.endswith(".txt"):

        match = re.fullmatch(
            r"entry[\s_]+(\d+)",
            identifier,
            flags=re.IGNORECASE
        )

        if match:
            return (
                f"{filename}#ENTRY "
                f"{int(match.group(1)):02d}"
            )

    elif filename.endswith(".md"):

        identifier = identifier.removeprefix(
            "section_"
        )

    return f"{filename}#{identifier}"


def calculate_retrieval_hit(
    reference_sources: list[str],
    retrieved_sources: list[str]
) -> bool | None:

    if not reference_sources:
        return None

    if any(
        source.endswith("(metadata)")
        for source in reference_sources
    ):
        return None

    expected = {
        normalize_source(source)
        for source in reference_sources
    }

    retrieved = {
        normalize_source(source)
        for source in retrieved_sources
    }

    return expected.issubset(retrieved)


def calculate_citation_precision(
    reference_sources: list[str],
    cited_sources: list[str]
) -> float | None:
    """Share of cited sources that are reference sources."""

    if not reference_sources or not cited_sources:
        return None

    if any(
        source.endswith("(metadata)")
        for source in reference_sources
    ):
        return None

    expected = {
        normalize_source(source)
        for source in reference_sources
    }

    cited = {
        normalize_source(source)
        for source in cited_sources
    }

    return len(cited & expected) / len(cited)


def mean_citation_precision(records) -> float | None:

    values = [
        calculate_citation_precision(
            record["reference_sources"],
            record["sources"]
        )
        for record in records
    ]

    values = [value for value in values if value is not None]

    return sum(values) / len(values) if values else None


if __name__ == "__main__":

    print("Inventory mapping:")

    print(INVENTORY_MAPPING)

    print(normalize_source(
        "castle_logs_autumn_2004.txt#entry_07"
    ))

    print(normalize_source(
        "staff_handbook_2004.md#section_2.2"
    ))