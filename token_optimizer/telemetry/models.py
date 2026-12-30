"""
telemetry/models.py

Defines the core data contracts for the telemetry layer.

Design principle: this module stores FACTS (raw token counts, which model/tier
was used), never DERIVED values (cost). Cost is computed at query time by
pricing.py using the pricing table that was active *at read time* if you want
current pricing, or a pinned historical table if you want accurate-as-of-call
cost. Baking cost_usd into the record at write time means historical numbers
silently rot when pricing changes and you can't recover the truth.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class ModelProvider(str, Enum):
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


class PricingTier(str, Enum):
    """
    Which rate card applied to this call. Some models (e.g. Gemini 1.5/2.x
    Pro) change price per-token once the context crosses a threshold
    (commonly 128k or 200k tokens depending on model). Recording the tier
    at write time means historical cost is reconstructable even after the
    pricing table itself changes.
    """

    STANDARD = "standard"
    LONG_CONTEXT = "long_context"  # crossed the model's context breakpoint


class TokenUsageRecord(BaseModel):
    """
    One row = one LLM API call. Written by the @track_tokens decorator
    immediately after a response is received. Never mutated after write.
    """

    # Identity
    record_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Provenance — where in the app did this call originate?
    endpoint_name: str = Field(
        ..., description="Logical call site, e.g. 'acme.chat.answer_query'"
    )
    provider: ModelProvider
    model_name: str = Field(..., description="Exact model string, e.g. 'gemini-2.5-flash'")

    # Raw usage — exactly what the SDK reported, no derived math
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    cached_tokens: int = Field(
        0, ge=0, description="Tokens served from provider-side cache (SDK-reported, not inferred)"
    )
    cache_write_tokens: int = Field(
        0, ge=0, description="Tokens written to cache on this call (Anthropic cache_creation, etc.)"
    )

    # Pricing context at call time
    pricing_tier: PricingTier = PricingTier.STANDARD

    # Cache bookkeeping (boolean is separate from cached_tokens count —
    # hit-ratio aggregation needs to average a bool, not threshold a count)
    cache_hit: bool = False

    # Optional performance/quality signals — cheap to capture now, useful later
    latency_ms: int | None = Field(None, ge=0)

    @field_validator("model_name")
    @classmethod
    def _model_name_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model_name must not be blank")
        return v

    @property
    def total_tokens(self) -> int:
        """Derived, computed on read — never stored."""
        return self.input_tokens + self.output_tokens

    model_config = {
        "use_enum_values": True,
    }