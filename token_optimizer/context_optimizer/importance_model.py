from __future__ import annotations
from pydantic import BaseModel, Field

class SignalBreakdown(BaseModel):
    """Per-signal contribution to a sentence's final importance score.
 
    Kept separate from the final score so each signal is independently
    testable and the combination logic stays transparent / debuggable.
    """
    numeric_entity_score: float = Field(ge=0.0, le=1.0)
    named_entity_score: float = Field(ge=0.0, le=1.0)
    quoted_statement_score: float = Field(ge=0.0, le=1.0)
    boilerplate_penalty: float = Field(ge=0.0, le=1.0)
    position_score: float = Field(ge=0.0, le=1.0)

class ImportanceResult(BaseModel):
    sentence: str
    score: float = Field(ge=0.0, le=1.0)
    breakdown: SignalBreakdown