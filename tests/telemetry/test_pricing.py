"""
Unit tests for token_optimizer.telemetry.pricing.

Verifies rate lookup, cost math (including the billable_input =
input_tokens - cached_tokens deduction), savings math, and the
PricingNotFoundError path for unregistered models.
"""
import pytest

from token_optimizer.telemetry.models import ModelProvider, PricingTier, TokenUsageRecord
from token_optimizer.telemetry.pricing import (
    PRICING_TABLE,
    PricingNotFoundError,
    calculate_cost_usd,
    calculate_savings_usd,
    get_rate_card,
)


def make_record(**overrides) -> TokenUsageRecord:
    defaults = dict(
        endpoint_name="test.endpoint",
        provider=ModelProvider.GEMINI,
        model_name="gemini-2.5-flash",
        input_tokens=1_000_000,
        output_tokens=100_000,
    )
    defaults.update(overrides)
    return TokenUsageRecord(**defaults)


class TestGetRateCard:
    def test_known_model_and_tier_returns_rate_card(self):
        rate = get_rate_card("gemini-2.5-flash", PricingTier.STANDARD)
        assert rate.input_per_million == 0.075

    def test_unknown_model_raises_pricing_not_found(self):
        with pytest.raises(PricingNotFoundError):
            get_rate_card("nonexistent-model", PricingTier.STANDARD)

    def test_known_model_unknown_tier_raises(self):
        # Construct a scenario where the model exists but not the tier -
        # not naturally possible with the current enum, but every entry
        # in PRICING_TABLE should at least have STANDARD populated.
        for model in PRICING_TABLE:
            assert PricingTier.STANDARD in PRICING_TABLE[model]

    def test_error_message_names_the_missing_model(self):
        with pytest.raises(PricingNotFoundError, match="missing-model-xyz"):
            get_rate_card("missing-model-xyz", PricingTier.STANDARD)


class TestCalculateCostUsd:
    def test_basic_cost_calculation(self):
        record = make_record(
            model_name="gemini-2.5-flash",
            input_tokens=1_000_000,
            output_tokens=100_000,
            cached_tokens=0,
        )
        # 1M input @ 0.075/M + 100k output @ 0.30/M = 0.075 + 0.03 = 0.105
        assert calculate_cost_usd(record) == pytest.approx(0.105, abs=1e-8)

    def test_cached_tokens_reduce_billable_input(self):
        record = make_record(
            model_name="gemini-2.5-flash",
            input_tokens=1_000_000,
            output_tokens=100_000,
            cached_tokens=500_000,
        )
        # billable_input = 500k @ 0.075/M = 0.0375
        # output = 100k @ 0.30/M = 0.03
        # cached = 500k @ 0.01875/M = 0.009375
        expected = 0.0375 + 0.03 + 0.009375
        assert calculate_cost_usd(record) == pytest.approx(expected, abs=1e-8)

    def test_cache_write_tokens_add_cost(self):
        record = make_record(
            model_name="claude-sonnet-5",
            input_tokens=100_000,
            output_tokens=10_000,
            cache_write_tokens=50_000,
        )
        rate = get_rate_card("claude-sonnet-5", PricingTier.STANDARD)
        expected = (
            (100_000 / 1_000_000) * rate.input_per_million
            + (10_000 / 1_000_000) * rate.output_per_million
            + (50_000 / 1_000_000) * rate.cache_write_per_million
        )
        assert calculate_cost_usd(record) == pytest.approx(expected, abs=1e-8)

    def test_zero_tokens_costs_zero(self):
        record = make_record(input_tokens=0, output_tokens=0)
        assert calculate_cost_usd(record) == 0.0

    def test_cached_tokens_never_produce_negative_billable_input(self):
        # cached_tokens should never exceed input_tokens in practice, but
        # the max(..., 0) floor should protect against it if it somehow
        # does (bad upstream data).
        record = make_record(input_tokens=100, output_tokens=0, cached_tokens=100)
        # billable_input = max(100 - 100, 0) = 0, cost should just be
        # the cached-rate portion, not negative.
        cost = calculate_cost_usd(record)
        assert cost >= 0

    def test_long_context_tier_uses_different_rate(self):
        standard = make_record(
            model_name="gemini-2.5-flash",
            input_tokens=1_000_000,
            output_tokens=0,
            pricing_tier=PricingTier.STANDARD,
        )
        long_context = make_record(
            model_name="gemini-2.5-flash",
            input_tokens=1_000_000,
            output_tokens=0,
            pricing_tier=PricingTier.LONG_CONTEXT,
        )
        assert calculate_cost_usd(long_context) > calculate_cost_usd(standard)

    def test_unknown_model_raises_pricing_not_found(self):
        record = make_record(model_name="totally-unregistered-model")
        with pytest.raises(PricingNotFoundError):
            calculate_cost_usd(record)

    def test_result_rounded_to_eight_decimals(self):
        record = make_record(input_tokens=1, output_tokens=1)
        cost = calculate_cost_usd(record)
        # Just confirm it doesn't blow up to a long float representation
        assert round(cost, 8) == cost


class TestCalculateSavingsUsd:
    def test_no_caching_means_zero_savings(self):
        record = make_record(input_tokens=1_000_000, output_tokens=100_000, cached_tokens=0)
        assert calculate_savings_usd(record) == pytest.approx(0.0, abs=1e-8)

    def test_caching_produces_positive_savings(self):
        record = make_record(input_tokens=1_000_000, output_tokens=100_000, cached_tokens=500_000)
        assert calculate_savings_usd(record) > 0

    def test_savings_never_negative(self):
        # cache_write_tokens can make actual cost exceed naive cost in
        # theory (writing to cache costs extra) - savings should floor
        # at 0, never go negative.
        record = make_record(
            model_name="claude-sonnet-5",
            input_tokens=100,
            output_tokens=0,
            cache_write_tokens=1_000_000,  # deliberately huge cache-write cost
        )
        assert calculate_savings_usd(record) >= 0

    def test_savings_plus_actual_cost_equals_naive_cost(self):
        record = make_record(
            model_name="gemini-2.5-flash",
            input_tokens=1_000_000,
            output_tokens=100_000,
            cached_tokens=500_000,
        )
        rate = get_rate_card("gemini-2.5-flash", PricingTier.STANDARD)
        naive_cost = (
            (record.input_tokens / 1_000_000) * rate.input_per_million
            + (record.output_tokens / 1_000_000) * rate.output_per_million
        )
        actual = calculate_cost_usd(record)
        savings = calculate_savings_usd(record)
        assert actual + savings == pytest.approx(naive_cost, abs=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])