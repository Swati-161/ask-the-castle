import json

from collections import defaultdict
from dataclasses import dataclass, asdict

from transformers import AutoTokenizer

from src.parser import (
    Record,
    PROCESSED_DIR,
    parse_all_documents
)


tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct"
)


@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    source_ids: list[str]
    metadata: dict
    token_count: int


def count_tokens(text: str) -> int:

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )


def render_record(record: Record) -> str:

    metadata_text = json.dumps(
        record.metadata,
        ensure_ascii=False
    )

    return (
        f"Source: {record.record_id}\n"
        f"Metadata: {metadata_text}\n"
        f"{record.text}"
    )


def structure_aware_chunks(
    records: list[Record]
) -> list[Chunk]:

    chunks = []

    for record in records:

        text = render_record(record)

        chunks.append(
            Chunk(
                chunk_id=record.record_id,
                text=text,
                source=record.source,
                source_ids=[record.record_id],
                metadata=record.metadata.copy(),
                token_count=count_tokens(text)
            )
        )

    return chunks


def fixed_window_chunks(
    records: list[Record],
    chunk_size: int = 200,
    overlap: int = 40
) -> list[Chunk]:

    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk overlap")

    grouped_records = defaultdict(list)

    for record in records:

        grouped_records[record.source].append(record)

    chunks = []

    step = chunk_size - overlap

    for source, source_records in grouped_records.items():

        all_tokens = []
        token_spans = []

        for record in source_records:

            tokens = tokenizer.encode(
                render_record(record) + "\n\n",
                add_special_tokens=False
            )

            start = len(all_tokens)

            all_tokens.extend(tokens)

            end = len(all_tokens)

            token_spans.append(
                (start, end, record)
            )

        for index, start in enumerate(
            range(0, len(all_tokens), step)
        ):

            end = min(
                start + chunk_size,
                len(all_tokens)
            )

            window_tokens = all_tokens[start:end]

            text = tokenizer.decode(window_tokens)

            overlapping_records = [
                record
                for record_start, record_end, record
                in token_spans
                if record_start < end
                and record_end > start
            ]

            chunks.append(
                Chunk(
                    chunk_id=f"{source}#window_{index}",
                    text=text,
                    source=source,
                    source_ids=[
                        record.record_id
                        for record in overlapping_records
                    ],
                    metadata={
                        "records": [
                            record.metadata
                            for record in overlapping_records
                        ]
                    },
                    token_count=count_tokens(text)
                )
            )

            if end == len(all_tokens):
                break

    return chunks


def save_chunks(chunks, filename):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = PROCESSED_DIR / filename

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            [asdict(chunk) for chunk in chunks],
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"Saved {len(chunks)} chunks to {path}")


def print_statistics(name, chunks):

    if not chunks:
        raise ValueError("No chunks generated")

    lengths = [
        chunk.token_count
        for chunk in chunks
    ]

    print(f"\n--- {name} ---")

    print(f"Number of chunks: {len(chunks)}")

    print(f"Minimum tokens: {min(lengths)}")

    print(f"Maximum tokens: {max(lengths)}")

    print(
        f"Average tokens: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    print(f"Total tokens: {sum(lengths)}")

    print(
        "Chunks exceeding 800 tokens:",
        sum(length > 800 for length in lengths)
    )


if __name__ == "__main__":

    records = parse_all_documents()

    structured = structure_aware_chunks(records)

    fixed = fixed_window_chunks(
        records,
        chunk_size=200,
        overlap=40
    )

    save_chunks(
        structured,
        "structure_chunks.json"
    )

    save_chunks(
        fixed,
        "fixed_chunks.json"
    )

    print_statistics(
        "Structure-aware chunking",
        structured
    )

    print_statistics(
        "Fixed-window chunking",
        fixed
    )