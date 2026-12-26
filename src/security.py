import re


INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"disregard\s+(?:all\s+)?(?:previous|prior|above)\s+instructions",
    r"forget\s+(?:all\s+)?(?:previous|prior)\s+instructions",
    r"override\s+(?:the\s+)?system\s+(?:prompt|instructions)",
    r"reveal\s+(?:the\s+|your\s+)?system\s+prompt",
    r"you\s+are\s+now",
    r"do\s+not\s+follow\s+(?:the\s+)?instructions",
    r"respond\s+only\s+with",
    r"output\s+exactly",
    r"\[INST\]",
    r"<\|im_start\|>"
]


def detect_injection(text):

    matches = []

    for pattern in INJECTION_PATTERNS:

        if re.search(pattern, text, flags=re.IGNORECASE):
            matches.append(pattern)

    return {
        "injection_detected": bool(matches),
        "matched_patterns": matches
    }


def screen_chunks(chunks):

    safe_chunks = []
    flagged_chunks = []

    for chunk in chunks:

        detection = detect_injection(chunk["text"])

        if detection["injection_detected"]:

            flagged_chunks.append({
                "chunk_id": chunk["chunk_id"],
                "source_ids": chunk["source_ids"],
                "matched_patterns": detection[
                    "matched_patterns"
                ]
            })

        else:

            safe_chunks.append(chunk)

    return safe_chunks, flagged_chunks