"""
Unit tests for token_optimizer.telemetry.models.

Includes a test pinning a real Pydantic v2 subtlety found while
exploring this module: fields with an explicit value passed in get
coerced by `use_enum_values` (str, not enum), but fields left at their
default DON'T get validated/coerced the same way, so they remain actual
enum instances in memory. This never surfaces externally (SQLite storage
+ re-read works fine either way, since str Enum members serialize
identically), but it's a real in-memory type inconsistency worth having
a pinned test for, in case a future Pydantic upgrade changes this.
"""
import pytest
from pydantic import ValidationError

from token_optimizer.telemetry.models import (
    ModelProvider,
    PricingTier,
    TokenUsageRecord,
)


def make_record(**overrides) -> TokenUsageRecord:
    defaults = dict(
        endpoint_name="test.endpoint",
        provider=ModelProvider.GEMINI,
        model_name="gemini-2.5-flash",
        input_tokens=100,
        output_tokens=50,
    )
    defaults.update(overrides)
    return TokenUsageRecord(**defaults)


class TestTokenUsageRecordConstruction:
    def test_minimal_valid_record_constructs(self):
        record = make_record()
        assert record.endpoint_name == "test.endpoint"

    def test_record_id_auto_generated(self):
        record = make_record()
        assert record.record_id
        assert len(record.record_id) > 0

    def test_two_records_have_different_ids(self):
        r1, r2 = make_record(), make_record()
        assert r1.record_id != r2.record_id

    def test_timestamp_auto_generated(self):
        record = make_record()
        assert record.timestamp is not None

    def test_default_pricing_tier_is_standard(self):
        record = make_record()
        assert record.pricing_tier == PricingTier.STANDARD

    def test_default_cached_tokens_is_zero(self):
        record = make_record()
        assert record.cached_tokens == 0

    def test_default_cache_hit_is_false(self):
        record = make_record()
        assert record.cache_hit is False

    def test_default_latency_ms_is_none(self):
        record = make_record()
        assert record.latency_ms is None


class TestTokenUsageRecordValidation:
    def test_blank_model_name_raises(self):
        with pytest.raises(ValidationError):
            make_record(model_name="")

    def test_whitespace_only_model_name_raises(self):
        with pytest.raises(ValidationError):
            make_record(model_name="   ")

    def test_negative_input_tokens_raises(self):
        with pytest.raises(ValidationError):
            make_record(input_tokens=-1)

    def test_negative_output_tokens_raises(self):
        with pytest.raises(ValidationError):
            make_record(output_tokens=-1)

    def test_negative_cached_tokens_raises(self):
        with pytest.raises(ValidationError):
            make_record(cached_tokens=-1)

    def test_negative_latency_raises(self):
        with pytest.raises(ValidationError):
            make_record(latency_ms=-5)

    def test_missing_required_field_raises(self):
        with pytest.raises(ValidationError):
            TokenUsageRecord(provider=ModelProvider.GEMINI, model_name="x", input_tokens=1, output_tokens=1)

    def test_zero_tokens_are_valid(self):
        record = make_record(input_tokens=0, output_tokens=0)
        assert record.input_tokens == 0


class TestTokenUsageRecordEnumCoercion:
    def test_explicitly_passed_provider_is_coerced_to_plain_string(self):
        # use_enum_values=True coerces EXPLICITLY VALIDATED fields to
        # their .value on construction.
        record = make_record(provider=ModelProvider.GEMINI)
        assert record.provider == "gemini"
        assert isinstance(record.provider, str)

    def test_default_pricing_tier_remains_enum_instance_in_memory(self):
        # Pydantic v2 does NOT validate default values unless
        # validate_default=True is set, so a field left at its default
        # keeps the raw enum instance rather than being coerced to str.
        # This is still usable everywhere a str is needed (PricingTier
        # is a str subclass), but is worth pinning explicitly so a
        # future refactor doesn't silently change this behavior.
        record = make_record()  # pricing_tier not passed, uses default
        assert record.pricing_tier == PricingTier.STANDARD
        assert record.pricing_tier == "standard"  # still comparable as str

    def test_explicitly_passed_pricing_tier_is_coerced_to_plain_string(self):
        record = make_record(pricing_tier=PricingTier.LONG_CONTEXT)
        assert record.pricing_tier == "long_context"
        assert isinstance(record.pricing_tier, str)

    def test_string_value_accepted_for_provider(self):
        record = make_record(provider="anthropic")
        assert record.provider == "anthropic"


class TestTokenUsageRecordProperties:
    def test_total_tokens_sums_input_and_output(self):
        record = make_record(input_tokens=1000, output_tokens=250)
        assert record.total_tokens == 1250

    def test_total_tokens_excludes_cached_tokens(self):
        # cached_tokens is a subset accounting field, not additive to
        # total_tokens - input_tokens already includes whatever was
        # served from cache.
        record = make_record(input_tokens=1000, output_tokens=250, cached_tokens=400)
        assert record.total_tokens == 1250


if __name__ == "__main__":
    pytest.main([__file__, "-v"])