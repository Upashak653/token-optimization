"""
telemetry/pricing.py

Converts raw TokenUsageRecord facts into cost (USD). Pricing changes over
time and by provider — this module is the ONLY place that knows current
rates, so a pricing update is a one-file change, not a data migration.

Rates are $ per 1M tokens, matching how providers publish pricing.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import ModelProvider, PricingTier, TokenUsageRecord


@dataclass(frozen=True)
class RateCard:
    input_per_million: float
    output_per_million: float
    cached_per_million: float  # cached/cache-read tokens, heavily discounted
    cache_write_per_million: float = 0.0  # some providers charge extra to write cache


# Model -> {tier -> RateCard}. Extend this as you add models/providers.
# NOTE: figures are placeholders — replace with the live rate card before
# trusting dashboard $ numbers. Keeping this centralized is the whole point.
PRICING_TABLE: dict[str, dict[PricingTier, RateCard]] = {
    "gemini-2.5-flash": {
        PricingTier.STANDARD: RateCard(
            input_per_million=0.075,
            output_per_million=0.30,
            cached_per_million=0.01875,
        ),
        PricingTier.LONG_CONTEXT: RateCard(
            input_per_million=0.15,
            output_per_million=0.60,
            cached_per_million=0.0375,
        ),
    },
    "gemini-2.5-pro": {
        PricingTier.STANDARD: RateCard(
            input_per_million=1.25,
            output_per_million=5.00,
            cached_per_million=0.3125,
        ),
        PricingTier.LONG_CONTEXT: RateCard(
            input_per_million=2.50,
            output_per_million=10.00,
            cached_per_million=0.625,
        ),
    },
    # Anthropic — cache_read is heavily discounted (~90% off), cache_write
    # carries a premium (~25% more than base input) since writing to
    # cache costs more than a normal call the first time. Figures below
    # are placeholders matching Anthropic's general pricing shape —
    # replace with the live rate card, same caveat as the Gemini entries.
    "claude-sonnet-5": {
        PricingTier.STANDARD: RateCard(
            input_per_million=3.00,
            output_per_million=15.00,
            cached_per_million=0.30,
            cache_write_per_million=3.75,
        ),
        PricingTier.LONG_CONTEXT: RateCard(
            input_per_million=6.00,
            output_per_million=22.50,
            cached_per_million=0.60,
            cache_write_per_million=7.50,
        ),
    },
    "claude-haiku-4-5": {
        PricingTier.STANDARD: RateCard(
            input_per_million=0.80,
            output_per_million=4.00,
            cached_per_million=0.08,
            cache_write_per_million=1.00,
        ),
        PricingTier.LONG_CONTEXT: RateCard(
            input_per_million=1.60,
            output_per_million=6.00,
            cached_per_million=0.16,
            cache_write_per_million=2.00,
        ),
    },
}


class PricingNotFoundError(KeyError):
    """Raised when a model/tier combination has no rate card entry."""


def get_rate_card(model_name: str, tier: PricingTier) -> RateCard:
    try:
        return PRICING_TABLE[model_name][tier]
    except KeyError as exc:
        raise PricingNotFoundError(
            f"No pricing entry for model={model_name!r} tier={tier!r}. "
            f"Add it to PRICING_TABLE in telemetry/pricing.py."
        ) from exc


def calculate_cost_usd(record: TokenUsageRecord) -> float:
    """
    Compute the cost of a single record using CURRENT pricing.
    This is intentionally recomputed at read time, never stored on the
    record, so historical rows stay accurate as pricing evolves and you
    can always ask "what would this have cost under today's rates".
    """
    tier = PricingTier(record.pricing_tier) if isinstance(record.pricing_tier, str) else record.pricing_tier
    rate = get_rate_card(record.model_name, tier)

    # Billable input tokens exclude ones served from cache
    billable_input = max(record.input_tokens - record.cached_tokens, 0)

    cost = (
        (billable_input / 1_000_000) * rate.input_per_million
        + (record.output_tokens / 1_000_000) * rate.output_per_million
        + (record.cached_tokens / 1_000_000) * rate.cached_per_million
        + (record.cache_write_tokens / 1_000_000) * rate.cache_write_per_million
    )
    return round(cost, 8)


def calculate_savings_usd(record: TokenUsageRecord) -> float:
    """
    What the call WOULD have cost with zero caching, minus what it
    actually cost — i.e. the dollar value the cache layer delivered.
    """
    tier = PricingTier(record.pricing_tier) if isinstance(record.pricing_tier, str) else record.pricing_tier
    rate = get_rate_card(record.model_name, tier)

    naive_cost = (
        (record.input_tokens / 1_000_000) * rate.input_per_million
        + (record.output_tokens / 1_000_000) * rate.output_per_million
    )
    actual_cost = calculate_cost_usd(record)
    return round(max(naive_cost - actual_cost, 0.0), 8)