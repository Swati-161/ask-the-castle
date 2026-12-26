from typing import Literal
from pydantic import BaseModel, ConfigDict


class GroundedAnswer(BaseModel):

    model_config = ConfigDict(extra="forbid")

    evidence_summary: str
    answer: str
    sources: list[str]
    confidence: Literal["high", "medium", "low"]