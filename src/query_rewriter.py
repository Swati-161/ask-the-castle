from pydantic import BaseModel, ConfigDict
from src.llm import generate_response


class RewrittenQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rewritten_query: str


REWRITE_SYSTEM_PROMPT = """
Rewrite the user's question into a clear search query
for a Hogwarts staff records retrieval system.

Rules:
- Correct spelling and grammatical errors.
- Expand common abbreviations when unambiguous.
- Preserve the original meaning.
- Preserve names, dates, numbers and identifiers.
- Preserve temporal constraints such as current,
  previous, spring and autumn.
- Do not introduce new facts or assumptions.
- Do not answer the question.
- If the question is already clear, leave it unchanged.

Return only the requested JSON output.
"""


def rewrite_query(question: str) -> dict:

    response = generate_response(
        system_prompt=REWRITE_SYSTEM_PROMPT,
        user_prompt=question,
        output_schema=RewrittenQuery.model_json_schema()
    )

    result = RewrittenQuery.model_validate_json(
        response.answer
    )

    rewritten = result.rewritten_query.strip()

    return {
        "original_query": question,
        "rewritten_query": rewritten or question,
        "rewrite_latency": response.latency,
        "rewrite_input_tokens": response.input_tokens,
        "rewrite_output_tokens": response.output_tokens
    }


if __name__ == "__main__":
    import json

    while True:
        question = input("\nEnter question: ")

        if question.lower() == "exit":
            break

        result = rewrite_query(question)

        print(json.dumps(result, indent=2))