from src.chunker import count_tokens
from src.retriever import build_context


def select_chunks(
    ranked_chunks: list[dict],
    token_budget: int = 800
) -> list[dict]:

    selected_chunks = []

    for chunk in ranked_chunks:

        candidate_chunks = selected_chunks + [chunk]

        candidate_context = build_context(
            candidate_chunks
        )

        if count_tokens(candidate_context) > token_budget:
            continue

        selected_chunks.append(chunk)

    return selected_chunks