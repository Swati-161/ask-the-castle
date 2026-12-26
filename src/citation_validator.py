def validate_citations(
    cited_sources: list[str],
    retrieved_chunks: list[dict]
) -> dict:

    available_sources = {
        source_id
        for chunk in retrieved_chunks
        for source_id in chunk["source_ids"]
    }

    invalid_sources = [
        source
        for source in cited_sources
        if source not in available_sources
    ]

    return {
        "citations_valid": len(invalid_sources) == 0,
        "invalid_sources": invalid_sources
    }

def validate_answer(
    answer: str,
    sources: list[str],
    confidence: str,
    retrieved_chunks: list[dict]
) -> dict:

    citation_result = validate_citations(
        sources,
        retrieved_chunks
    )

    errors = []

    is_abstention = (
        answer.strip().lower().rstrip(".")
        == "i don't know"
    )

    if not answer.strip():
        errors.append("Empty answer")

    if is_abstention:

        if sources:
            errors.append("Abstention contains citations")

        if confidence != "low":
            errors.append("Abstention must have low confidence")

    else:

        if not sources:
            errors.append("Answer has no citations")

        if "i don't know" in answer.lower():
            errors.append("Non-standard or contradictory abstention")

    if not citation_result["citations_valid"]:
        errors.append("Invalid source IDs")

    return {
        **citation_result,
        "is_abstention": is_abstention,
        "response_valid": len(errors) == 0,
        "validation_errors": errors
    }