import calendar
import re

from src.parser import DATA_DIR


AGGREGATION_CUES = [
    r"\bhow many\b",
    r"\bhow often\b",
    r"\bnumber of\b",
    r"\bno\.? of\b",
    r"\bcount\b",
    r"\btotal\b",
    r"\baltogether\b",
    r"\bin all\b",
    r"\bsum\b"
]

ENTRY_WORDS = {"entry", "entries", "log", "logs"}

TERM_WORDS = {
    "autumn": "autumn",
    "fall": "autumn",
    "spring": "spring"
}

TAG_SYNONYMS = {
    "locked down": "lockdown",
    "lock down": "lockdown",
    "infirmary": "hospital-wing",
    "hospital wing": "hospital-wing"
}

ROLE_SYNONYMS = {
    "groundskeeper": "keeper of keys and grounds",
    "gamekeeper": "keeper of keys and grounds",
    "nurse": "matron"
}

# Role parts like "Hospital Wing" or "Care of Magical Creatures"
# name departments, not people, and would turn topic words into
# author filters.
PERSON_TITLE_WORDS = {
    "professor", "keeper", "matron", "headmistress", "caretaker"
}

MONTHS = {
    name.lower(): number
    for number, name in enumerate(calendar.month_name)
    if name
}

DEFAULT_YEAR = 2004


def normalize(text: str) -> str:

    text = text.lower().replace("'s", "")

    return re.sub(r"[^a-z0-9\-: ]+", " ", text)


def singular(word: str) -> str:

    return word[:-1] if word.endswith("s") else word


def has_aggregation_cue(question: str) -> bool:

    text = normalize(question)

    return any(
        re.search(pattern, text)
        for pattern in AGGREGATION_CUES
    )


def load_author_aliases() -> dict[str, str]:

    path = DATA_DIR / "staff_handbook_2004.md"

    aliases = {}

    for line in path.read_text(encoding="utf-8").splitlines():

        cells = [cell.strip() for cell in line.strip("|").split("|")]

        if len(cells) != 3 or cells[0] in {"Full name", "---"}:
            continue

        full_name, role, log_name = cells

        if not re.fullmatch(r"[A-Z][a-z]+ [A-Z][a-z]+", full_name):
            continue

        first, last = full_name.lower().split()

        aliases[full_name.lower()] = full_name
        aliases[first] = full_name
        aliases[last] = full_name
        aliases[log_name.lower()] = full_name

        for part in re.split(r"[;,]", role):

            part = part.strip().lower()

            if PERSON_TITLE_WORDS & set(part.split()):
                aliases[part] = full_name

    for synonym, role in ROLE_SYNONYMS.items():
        if role in aliases:
            aliases[synonym] = aliases[role]

    return aliases


AUTHOR_ALIASES = load_author_aliases()


def find_terms(text: str) -> set[str]:

    return {
        term
        for word, term in TERM_WORDS.items()
        if re.search(rf"\b{word}\b", text)
    }


def find_authors(text: str) -> set[str]:

    return {
        full_name
        for alias, full_name in AUTHOR_ALIASES.items()
        if re.search(rf"\b{re.escape(alias)}\b", text)
    }


def find_tags(text: str, available_tags: list[str]) -> set[str]:

    for phrase, tag in TAG_SYNONYMS.items():
        text = text.replace(phrase, tag)

    words = {singular(word) for word in text.split()}

    return {
        tag
        for tag in available_tags
        if singular(tag) in words
    }


def find_month_range(text: str) -> tuple[str, str] | None:

    for name, number in MONTHS.items():

        match = re.search(
            rf"\b{name}\b(?:\s+(\d{{4}}))?", text
        )

        if match is None:
            continue

        year = int(match.group(1) or DEFAULT_YEAR)

        last_day = calendar.monthrange(year, number)[1]

        return (
            f"{year}-{number:02d}-01",
            f"{year}-{number:02d}-{last_day:02d}"
        )

    return None


def extract_constraints(
    question: str,
    available_tags: list[str]
) -> dict:

    text = normalize(question)

    terms = find_terms(text)
    authors = find_authors(text)
    tags = find_tags(text, available_tags)
    month_range = find_month_range(text)

    return {
        "terms": sorted(terms),
        "authors": sorted(authors),
        "tags": sorted(tags),
        "start_date": month_range[0] if month_range else None,
        "end_date": month_range[1] if month_range else None,
        "mentions_entries": bool(
            ENTRY_WORDS & set(text.split())
        )
    }


if __name__ == "__main__":

    import json

    tags = ["lockdown", "wards", "harvest", "hospital-wing"]

    while True:

        question = input("\nQuestion: ")

        if question.lower() == "exit":
            break

        print(json.dumps(
            extract_constraints(question, tags), indent=2
        ))
