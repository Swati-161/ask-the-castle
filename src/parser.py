import re
import csv

from pathlib import Path
from dataclasses import dataclass, asdict
import json


DATA_DIR = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "raw"
)

PROCESSED_DIR = DATA_DIR.parent / "processed"


@dataclass
class Record:
    record_id: str
    source: str
    text: str
    metadata: dict


def parse_logs(path: Path) -> list[Record]:

    content = path.read_text(encoding="utf-8")

    pattern = r"^### ENTRY\s+(\d+)[ \t]*$"

    parts = re.split(
        pattern,
        content,
        flags=re.MULTILINE
    )

    records = []

    term = (
        "autumn"
        if "autumn" in path.name
        else "spring"
    )

    for i in range(1, len(parts), 2):

        entry_number = parts[i]

        entry_content = parts[i + 1].strip()

        metadata_line, separator, text = (
            entry_content.partition("\n")
        )

        fields = [
            field.strip()
            for field in metadata_line.split("|")
        ]

        if len(fields) != 4 or not separator:
            raise ValueError(
                f"Invalid metadata in "
                f"{path.name}, entry {entry_number}"
            )

        date, term_day, author, tags = [
            field.split(":", 1)[1].strip()
            for field in fields
        ]

        record = Record(
            record_id=(
                f"{path.name}#entry_{entry_number}"
            ),
            source=path.name,
            text=text.strip(),
            metadata={
                "document_type": "log",
                "entry_number": int(entry_number),
                "date": date,
                "term_day": int(term_day),
                "author": author,
                "tags": [
                    tag.strip()
                    for tag in tags.split(",")
                    if tag.strip()
                ],
                "term": term,
                "year": 2004
            }
        )

        records.append(record)

    if not records:
        raise ValueError(f"No entries found in {path.name}")

    return records


def parse_handbook(path: Path) -> list[Record]:

    content = path.read_text(encoding="utf-8")

    edition = int(
        re.search(r"\d{4}", path.stem).group()
    )

    pattern = r"^(#{2,6})[ \t]+(.+)$"

    headings = list(
        re.finditer(
            pattern,
            content,
            flags=re.MULTILINE
        )
    )

    records = []

    heading_stack = []

    if not headings:
        raise ValueError(
            f"No section headings found in {path.name}"
        )

    # Preserve the introduction
    preamble = content[:headings[0].start()].strip()

    if preamble:
        records.append(
            Record(
                record_id=f"{path.name}#preamble",
                source=path.name,
                text=preamble,
                metadata={
                    "document_type": "handbook",
                    "edition": edition,
                    "section": "preamble"
                }
            )
        )

    for i, heading in enumerate(headings):

        heading_level = len(heading.group(1))

        section_title = heading.group(2).strip()

        # Remove headings that are not ancestors
        while (
            heading_stack
            and heading_stack[-1][0] >= heading_level
        ):
            heading_stack.pop()

        heading_stack.append(
            (heading_level, section_title)
        )

        section_path = " > ".join(
            title for _, title in heading_stack
        )

        start = heading.end()

        end = (
            headings[i + 1].start()
            if i + 1 < len(headings)
            else len(content)
        )

        section_text = content[start:end].strip()

        if not section_text:
            continue

        section_match = re.match(
            r"(\d+(?:\.\d+)*)",
            section_title
        )

        section_number = (
            section_match.group(1)
            if section_match
            else section_title
        )

        records.append(
            Record(
                record_id=(
                    f"{path.name}#section_{section_number}"
                ),
                source=path.name,
                text=f"{section_path}\n{section_text}",
                metadata={
                    "document_type": "handbook",
                    "edition": edition,
                    "section": section_number,
                    "section_title": section_title,
                    "section_path": section_path,
                    "heading_level": heading_level
                }
            )
        )

    return records

def parse_inventory(path: Path) -> list[Record]:

    records = []

    with path.open("r", encoding="utf-8-sig") as file:

        reader = csv.DictReader(file)

        for row_number, row in enumerate(reader, start=1):

            text = "\n".join(
                f"{key}: {value}"
                for key, value in row.items()
            )

            records.append(
                Record(
                    record_id=(
                        f"{path.name}#row_{row_number}"
                    ),
                    source=path.name,
                    text=text,
                    metadata={
                        "document_type": "inventory",
                        "row_number": row_number,
                        "fields": row
                    }
                )
            )

    return records


def parse_all_documents() -> list[Record]:

    records = []

    for filename in [
        "castle_logs_autumn_2004.txt",
        "castle_logs_spring_2004.txt"
    ]:
        records.extend(
            parse_logs(DATA_DIR / filename)
        )

    for filename in [
        "staff_handbook_2004.md",
        "staff_handbook_2003.md"
    ]:
        records.extend(
            parse_handbook(DATA_DIR / filename)
        )

    records.extend(
        parse_inventory(DATA_DIR / "inventory.csv")
    )

    return records


if __name__ == "__main__":

    records = parse_all_documents()

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = PROCESSED_DIR / "records.json"

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            [asdict(record) for record in records],
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"Total records: {len(records)}")

    for document_type in [
        "log", "handbook", "inventory"
    ]:

        count = sum(
            record.metadata["document_type"]
            == document_type
            for record in records
        )

        print(f"{document_type}: {count}")

    print("\nSample record:")
    print(json.dumps(asdict(records[0]), indent=2))

    print(f"\nSaved to {output_path}")