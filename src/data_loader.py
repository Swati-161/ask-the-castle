
from pathlib import Path
import json

# Path to the dataset directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Knowledge files
KNOWLEDGE_FILES = [
    "castle_logs_autumn_2004.txt",
    "castle_logs_spring_2004.txt",
    "staff_handbook_2004.md",
    "staff_handbook_2003.md",
    "inventory.csv"
]


def load_documents() -> str:
    documents = []

    for filename in KNOWLEDGE_FILES:
        file_path = DATA_DIR / filename

        content = file_path.read_text(encoding="utf-8")

        documents.append(
            f"SOURCE: {filename}\n\n{content}"
        )

    return "\n\n".join(documents)


def load_eval_questions() -> list:
    file_path = DATA_DIR / "eval_questions.json"

    with open(file_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    return questions


# Test the functions
if __name__ == "__main__":
    documents = load_documents()
    questions = load_eval_questions()

    print(documents[:1000])
    print("Total characters:", len(documents))

    print("Total questions:", len(questions))
    print("First question:", questions[0])
