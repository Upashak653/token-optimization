"""
router/sla_budget_router.py

Given a hard cost ceiling (max_cost_usd), decides: can the preferred
model handle this request as-is? If not, how much compression would be
needed to fit the preferred model under budget -- and if that
compression would be too aggressive (risking real information loss),
falls back to a cheaper model instead, only compressing that fallback
if still necessary.

Reuses telemetry/pricing.py's REAL rate cards (PRICING_TABLE,
get_rate_card) rather than a separate hardcoded pricing table -- that
module's own docstring states it is "the ONLY place that knows current
rates" specifically so a pricing update is a one-file change; a second
parallel pricing dict elsewhere would silently drift out of sync with
it and give inconsistent cost estimates for the same model depending on
which endpoint you called. Unknown models raise PricingNotFoundError
(bubbled up as an HTTP error by the API layer), consistent with how
every other pricing-aware endpoint in this project already behaves --
no silent fallback to a guessed default rate.

Only accounts for INPUT tokens in the compression/routing decision
(this module's whole job is "how much input context can I afford"),
but the returned cost estimate is input-only by design -- callers who
also want output-token cost folded in should add that themselves using
the same rate card's output_per_million, since expected output length
is a separate estimation problem this module doesn't try to solve.
"""

from __future__ import annotations

from dataclasses import dataclass

from token_optimizer.telemetry.models import PricingTier
from token_optimizer.telemetry.pricing import PricingNotFoundError, get_rate_card


@dataclass
class SLABudgetDecision:
    routed_model: str
    requires_compression: bool
    target_compression_ratio: float
    estimated_cost_usd: float
    reason: str


def calculate_sla_budget(
    *,
    raw_token_count: int,
    max_cost_usd: float,
    preferred_model: str,
    fallback_model: str,
    pricing_tier: PricingTier = PricingTier.STANDARD,
    min_compression_ratio: float = 0.4,
    absolute_floor_ratio: float = 0.2,
) -> SLABudgetDecision:
    """
    min_compression_ratio: the most aggressive compression considered
    "safe" for the PREFERRED model before falling back to a cheaper
    model instead -- e.g. 0.4 means "don't ask the preferred model's
    context to be compressed below 40% of its original size just to
    hit budget; switch models instead if it would need to go lower."

    absolute_floor_ratio: last-resort minimum retention even for the
    FALLBACK model, so the function never recommends compressing a
    request down to near-nothing just to technically satisfy a cost
    ceiling that's unrealistically tight for the actual content size.

    Raises PricingNotFoundError (not a silent fallback) if either model
    name isn't in the real pricing table -- consistent with every other
    pricing-aware code path in this project.
    """
    if raw_token_count <= 0:
        raise ValueError("raw_token_count must be positive")
    if max_cost_usd <= 0:
        raise ValueError("max_cost_usd must be positive")

    preferred_rate = get_rate_card(preferred_model, pricing_tier).input_per_million / 1_000_000
    fallback_rate = get_rate_card(fallback_model, pricing_tier).input_per_million / 1_000_000

    # 1. Does the preferred model fit as-is, no compression needed?
    raw_cost_preferred = raw_token_count * preferred_rate
    if raw_cost_preferred <= max_cost_usd:
        return SLABudgetDecision(
            routed_model=preferred_model,
            requires_compression=False,
            target_compression_ratio=1.0,
            estimated_cost_usd=raw_cost_preferred,
            reason=f"{preferred_model} fits budget natively, no compression needed",
        )

    # 2. Can compressing the preferred model's context bring it under
    #    budget without exceeding the "too aggressive" threshold?
    required_ratio_preferred = (max_cost_usd / preferred_rate) / raw_token_count
    if required_ratio_preferred >= min_compression_ratio:
        return SLABudgetDecision(
            routed_model=preferred_model,
            requires_compression=True,
            target_compression_ratio=round(required_ratio_preferred, 3),
            estimated_cost_usd=max_cost_usd,
            reason=(
                f"{preferred_model} fits budget after compressing to "
                f"{round(required_ratio_preferred * 100, 1)}% of original size"
            ),
        )

    # 3. Compression alone would be too aggressive for the preferred
    #    model -- does the fallback model fit natively instead?
    raw_cost_fallback = raw_token_count * fallback_rate
    if raw_cost_fallback <= max_cost_usd:
        return SLABudgetDecision(
            routed_model=fallback_model,
            requires_compression=False,
            target_compression_ratio=1.0,
            estimated_cost_usd=raw_cost_fallback,
            reason=(
                f"{preferred_model} would need compression below the "
                f"{round(min_compression_ratio * 100)}% safety floor; "
                f"routed to {fallback_model} instead, which fits natively"
            ),
        )

    # 4. Even the fallback model needs compression -- apply the
    #    absolute floor ratio as a last resort, capping cost at budget.
    required_ratio_fallback = (max_cost_usd / fallback_rate) / raw_token_count
    final_ratio = max(required_ratio_fallback, absolute_floor_ratio)
    estimated_cost = min(raw_token_count * final_ratio * fallback_rate, max_cost_usd)

    return SLABudgetDecision(
        routed_model=fallback_model,
        requires_compression=True,
        target_compression_ratio=round(final_ratio, 3),
        estimated_cost_usd=round(estimated_cost, 8),
        reason=(
            f"even {fallback_model} exceeds budget uncompressed; compressing "
            f"to {round(final_ratio * 100, 1)}% (floor-limited at "
            f"{round(absolute_floor_ratio * 100)}% minimum retention)"
        ),
    )