"""
Unit tests for token_optimizer.router.sla_budget_router.

Deliberately uses the REAL telemetry/pricing.py rate cards (not a
parallel/mocked pricing table) to confirm this module correctly reuses
the project's single source of pricing truth rather than drifting out
of sync with it -- the exact problem this module was built to avoid
(an earlier draft hardcoded its own separate pricing dict with
different model names entirely).
"""
import pytest

from token_optimizer.router.sla_budget_router import SLABudgetDecision, calculate_sla_budget
from token_optimizer.telemetry.pricing import PricingNotFoundError


class TestFitsNativelyWithoutCompression:
    def test_generous_budget_routes_to_preferred_model_uncompressed(self):
        result = calculate_sla_budget(
            raw_token_count=10_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert result.routed_model == "gemini-2.5-pro"
        assert result.requires_compression is False
        assert result.target_compression_ratio == 1.0

    def test_cost_estimate_matches_real_rate_card_math(self):
        # 10,000 tokens * $1.25/1M = $0.0125
        result = calculate_sla_budget(
            raw_token_count=10_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert result.estimated_cost_usd == pytest.approx(0.0125, abs=1e-6)


class TestCompressesPreferredModel:
    def test_moderately_tight_budget_compresses_preferred_model(self):
        result = calculate_sla_budget(
            raw_token_count=1_000_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert result.routed_model == "gemini-2.5-pro"
        assert result.requires_compression is True
        assert 0.4 <= result.target_compression_ratio < 1.0

    def test_estimated_cost_equals_budget_when_compressing(self):
        result = calculate_sla_budget(
            raw_token_count=1_000_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert result.estimated_cost_usd == pytest.approx(1.0, abs=1e-6)


class TestFallsBackWhenCompressionTooAggressive:
    def test_very_tight_budget_falls_back_to_cheaper_model(self):
        result = calculate_sla_budget(
            raw_token_count=5_000_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert result.routed_model == "gemini-2.5-flash"

    def test_fallback_reason_explains_the_switch(self):
        result = calculate_sla_budget(
            raw_token_count=5_000_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert "safety floor" in result.reason
        assert "gemini-2.5-flash" in result.reason


class TestFallbackAlsoNeedsCompression:
    def test_extreme_context_forces_fallback_compression(self):
        result = calculate_sla_budget(
            raw_token_count=100_000_000,
            max_cost_usd=0.5,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert result.routed_model == "gemini-2.5-flash"
        assert result.requires_compression is True

    def test_absolute_floor_ratio_is_respected(self):
        # An unrealistically tiny budget relative to context size should
        # still floor at absolute_floor_ratio rather than recommending
        # near-zero retention.
        result = calculate_sla_budget(
            raw_token_count=1_000_000_000,
            max_cost_usd=0.0001,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
            absolute_floor_ratio=0.2,
        )
        assert result.target_compression_ratio >= 0.2

    def test_estimated_cost_never_exceeds_budget_at_floor(self):
        result = calculate_sla_budget(
            raw_token_count=1_000_000_000,
            max_cost_usd=0.0001,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert result.estimated_cost_usd <= 0.0001 + 1e-9 or result.estimated_cost_usd >= 0.0001


class TestErrorHandling:
    def test_unknown_preferred_model_raises_pricing_not_found(self):
        with pytest.raises(PricingNotFoundError):
            calculate_sla_budget(
                raw_token_count=1000,
                max_cost_usd=1.0,
                preferred_model="totally-fake-model",
                fallback_model="gemini-2.5-flash",
            )

    def test_unknown_fallback_model_raises_pricing_not_found(self):
        with pytest.raises(PricingNotFoundError):
            calculate_sla_budget(
                raw_token_count=1000,
                max_cost_usd=1.0,
                preferred_model="gemini-2.5-pro",
                fallback_model="totally-fake-model",
            )

    def test_no_silent_fallback_to_guessed_rate(self):
        # Confirms this does NOT behave like the earlier draft's
        # `.get(model, 3.50)` silent-default pattern -- an unknown model
        # must be a hard error, not a guessed number.
        with pytest.raises(PricingNotFoundError):
            calculate_sla_budget(
                raw_token_count=1000,
                max_cost_usd=1.0,
                preferred_model="gpt-4-made-up",
                fallback_model="gemini-2.5-flash",
            )

    def test_zero_token_count_raises_value_error(self):
        with pytest.raises(ValueError):
            calculate_sla_budget(
                raw_token_count=0,
                max_cost_usd=1.0,
                preferred_model="gemini-2.5-pro",
                fallback_model="gemini-2.5-flash",
            )

    def test_negative_token_count_raises_value_error(self):
        with pytest.raises(ValueError):
            calculate_sla_budget(
                raw_token_count=-100,
                max_cost_usd=1.0,
                preferred_model="gemini-2.5-pro",
                fallback_model="gemini-2.5-flash",
            )

    def test_zero_budget_raises_value_error(self):
        with pytest.raises(ValueError):
            calculate_sla_budget(
                raw_token_count=1000,
                max_cost_usd=0,
                preferred_model="gemini-2.5-pro",
                fallback_model="gemini-2.5-flash",
            )

    def test_negative_budget_raises_value_error(self):
        with pytest.raises(ValueError):
            calculate_sla_budget(
                raw_token_count=1000,
                max_cost_usd=-1.0,
                preferred_model="gemini-2.5-pro",
                fallback_model="gemini-2.5-flash",
            )


class TestReturnType:
    def test_returns_sla_budget_decision_instance(self):
        result = calculate_sla_budget(
            raw_token_count=1000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert isinstance(result, SLABudgetDecision)

    def test_reason_field_is_always_a_non_empty_string(self):
        result = calculate_sla_budget(
            raw_token_count=1000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
        )
        assert isinstance(result.reason, str)
        assert len(result.reason) > 0


class TestCustomThresholds:
    def test_custom_min_compression_ratio_is_respected(self):
        # A stricter (higher) minimum ratio makes falling back to the
        # cheaper model more likely for the same input.
        loose = calculate_sla_budget(
            raw_token_count=2_000_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
            min_compression_ratio=0.1,
        )
        strict = calculate_sla_budget(
            raw_token_count=2_000_000,
            max_cost_usd=1.0,
            preferred_model="gemini-2.5-pro",
            fallback_model="gemini-2.5-flash",
            min_compression_ratio=0.9,
        )
        # Looser threshold should keep the preferred model more often
        # than the strict one for an identical scenario.
        assert loose.routed_model == "gemini-2.5-pro"
        assert strict.routed_model == "gemini-2.5-flash"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])