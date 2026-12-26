import re


def extract_metadata_filter(question: str) -> dict | None:

    question = question.lower()

    conditions = []

    # Detect explicit term references
    terms = re.findall(
        r"\b(autumn|spring)\b",
        question
    )

    unique_terms = set(terms)

    if len(unique_terms) == 1:

        conditions.append({
            "term": terms[0]
        })

    # Detect explicit handbook editions
    editions = re.findall(
        r"\b(2003|2004)\b",
        question
    )

    unique_editions = set(editions)

    if (
        "handbook" in question
        and len(unique_editions) == 1
        and not unique_terms
    ):

        conditions.append({
            "edition": int(editions[0])
        })

    # Detect explicit term day
    day_match = re.search(
        r"\bterm[\s-]+day\s+(\d+)\b",
        question
    )

    if day_match:

        conditions.append({
            "term_day": int(day_match.group(1))
        })

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


if __name__ == "__main__":

    while True:

        question = input("\nEnter question: ")

        if not question:
            break

        print(extract_metadata_filter(question))