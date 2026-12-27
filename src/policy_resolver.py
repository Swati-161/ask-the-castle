import json
import re

from src.parser import PROCESSED_DIR


TIME = r"\d{1,2}:\d{2}"
HOURS = r"\d+\s*hours?"

POLICY_TOPICS = {
    "student curfew": {
        "question_patterns": [
            r"\bcurfew\b",
            r"\b(by when|what time)\b.*\bcommon rooms?\b"
        ],
        "source_pattern": r"\bcurfew\b",
        "value_pattern": TIME
    },
    "maximum Quidditch practice length": {
        "question_patterns": [
            r"\bpracti[cs]e\b.*\b(how long|length|limit|max\w*)\b",
            r"\b(how long|length|limit|max\w*)\b.*\bpracti[cs]e\b",
            r"\btime limit\b.*\btraining\b"
        ],
        "source_pattern": r"\bpracti[cs]es?\b",
        "value_pattern": HOURS
    },
    "W-47 alert procedure": {
        "question_patterns": [
            r"\b(w-?47|overload)\b.*\b(mean|procedure|supposed to|should be done|what to do)\b",
            r"\b(mean|procedure|supposed to|should be done|what to do)\b.*\b(w-?47|overload)\b"
        ],
        "source_pattern": r"\bW-47\b",
        "value_pattern": None
    }
}


def load_records() -> list[dict]:

    with (PROCESSED_DIR / "records.json").open(
        "r", encoding="utf-8"
    ) as file:

        return json.load(file)


def handbook_effective_dates(records: list[dict]) -> dict[int, str]:

    dates = {}

    for record in records:

        metadata = record["metadata"]

        if (
            metadata["document_type"] != "handbook"
            or metadata["section"] != "preamble"
        ):
            continue

        match = re.search(
            r"in force from the autumn term of (\d{4})",
            record["text"],
            flags=re.IGNORECASE
        )

        year = int(match.group(1)) if match else metadata["edition"]

        dates[metadata["edition"]] = f"{year}-09-01"

    return dates


def policy_sources(records: list[dict]) -> list[dict]:
    """Handbook sections and policy-tagged logs, each with the date it took effect."""

    edition_dates = handbook_effective_dates(records)

    sources = []

    for record in records:

        metadata = record["metadata"]

        if metadata["document_type"] == "handbook":

            if metadata["section"] == "preamble":
                continue

            effective_date = edition_dates[metadata["edition"]]

        elif (
            metadata["document_type"] == "log"
            and "policy" in metadata.get("tags", [])
        ):

            effective_date = metadata["date"]

        else:
            continue

        sources.append({
            "source_id": record["record_id"],
            "text": record["text"],
            "effective_date": effective_date
        })

    return sources


def extract_value(
    text: str,
    source_pattern: str,
    value_pattern: str | None
) -> str | None:

    if value_pattern is None:
        return None

    sentences = re.split(r"(?<=[.!?])\s+|\n", text)

    for sentence in sentences:

        if not re.search(source_pattern, sentence, flags=re.IGNORECASE):
            continue

        change = re.search(
            rf"from\s+\**({value_pattern})\**\s+to\s+\**({value_pattern})",
            sentence,
            flags=re.IGNORECASE
        )

        if change:
            return change.group(2)

        value = re.search(value_pattern, sentence, flags=re.IGNORECASE)

        if value:
            return value.group(0)

    # Handbook sections name the topic in the heading, not
    # in the sentence that states the value.
    value = re.search(value_pattern, text, flags=re.IGNORECASE)

    return value.group(0) if value else None


class PolicyResolver:

    def __init__(self):

        self.sources = policy_sources(load_records())

    def topics_for(self, question: str) -> list[str]:

        text = question.lower()

        return [
            topic
            for topic, config in POLICY_TOPICS.items()
            if any(
                re.search(pattern, text)
                for pattern in config["question_patterns"]
            )
        ]

    def timeline(self, topic: str) -> list[dict]:
        """Every record stating this rule, newest first."""

        config = POLICY_TOPICS[topic]

        entries = []

        for source in self.sources:

            if not re.search(
                config["source_pattern"],
                source["text"],
                flags=re.IGNORECASE
            ):
                continue

            entries.append({
                "source_id": source["source_id"],
                "effective_date": source["effective_date"],
                "value": extract_value(
                    source["text"],
                    config["source_pattern"],
                    config["value_pattern"]
                )
            })

        return sorted(
            entries,
            key=lambda entry: entry["effective_date"],
            reverse=True
        )

    def resolve(self, question: str) -> list[dict]:

        resolved = []

        for topic in self.topics_for(question):

            timeline = self.timeline(topic)

            if timeline:
                resolved.append({
                    "topic": topic,
                    "current": timeline[0],
                    "superseded": timeline[1:]
                })

        return resolved


def describe(entry: dict) -> str:

    value = f"{entry['value']} per " if entry["value"] else ""

    return (
        f"{value}{entry['source_id']} "
        f"(effective {entry['effective_date']})"
    )


def build_policy_note(
    policies: list[dict],
    available_sources: set[str]
) -> str:

    lines = []

    for policy in policies:

        if policy["current"]["source_id"] not in available_sources:
            continue

        superseded = [
            describe(entry)
            for entry in policy["superseded"]
            if entry["source_id"] in available_sources
        ]

        line = (
            f"- {policy['topic']}: CURRENT rule is "
            f"{describe(policy['current'])}."
        )

        if superseded:
            line += " Superseded: " + "; ".join(superseded) + "."

        lines.append(line)

    if not lines:
        return ""

    return (
        "Current rules (records compared by effective date; "
        "the newest record wins):\n"
        + "\n".join(lines)
    )


if __name__ == "__main__":

    resolver = PolicyResolver()

    while True:

        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        print(json.dumps(resolver.resolve(question), indent=2))
