"""
Unit tests for token_optimizer.telemetry.decorator.

Uses fake response objects (SimpleNamespace) shaped like the google-genai
SDK's usage_metadata, and an in-memory fake sink so no real SQLite file
or model call is needed.
"""
from types import SimpleNamespace

import pytest

from token_optimizer.telemetry.decorator import (
    LONG_CONTEXT_THRESHOLD,
    _extract_gemini_usage,
    _resolve_tier,
    track_tokens,
)
from token_optimizer.telemetry.models import ModelProvider, PricingTier, TokenUsageRecord
from token_optimizer.telemetry.sink import MetricsSink


class FakeSink(MetricsSink):
    """In-memory sink for test isolation - no file I/O."""

    def __init__(self):
        self.records: list[TokenUsageRecord] = []

    def write(self, record: TokenUsageRecord) -> None:
        self.records.append(record)

    def read_all(self) -> list[TokenUsageRecord]:
        return list(self.records)

    def read_since(self, since_iso: str) -> list[TokenUsageRecord]:
        return [r for r in self.records if r.timestamp.isoformat() >= since_iso]


def fake_gemini_response(input_tokens=100, output_tokens=50, cached_tokens=0):
    return SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=input_tokens,
            candidates_token_count=output_tokens,
            cached_content_token_count=cached_tokens,
        )
    )


# --- _extract_gemini_usage --------------------------------------------------

class TestExtractGeminiUsage:
    def test_extracts_all_three_fields(self):
        response = fake_gemini_response(input_tokens=200, output_tokens=80, cached_tokens=30)
        usage = _extract_gemini_usage(response)
        assert usage == {"input_tokens": 200, "output_tokens": 80, "cached_tokens": 30}

    def test_missing_usage_metadata_raises_value_error(self):
        response = SimpleNamespace()  # no usage_metadata attribute
        with pytest.raises(ValueError, match="usage_metadata"):
            _extract_gemini_usage(response)

    def test_none_field_values_default_to_zero(self):
        response = SimpleNamespace(
            usage_metadata=SimpleNamespace(
                prompt_token_count=None,
                candidates_token_count=None,
                cached_content_token_count=None,
            )
        )
        usage = _extract_gemini_usage(response)
        assert usage == {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


# --- _resolve_tier -----------------------------------------------------------

class TestResolveTier:
    def test_below_threshold_is_standard(self):
        assert _resolve_tier(LONG_CONTEXT_THRESHOLD - 1) == PricingTier.STANDARD

    def test_above_threshold_is_long_context(self):
        assert _resolve_tier(LONG_CONTEXT_THRESHOLD + 1) == PricingTier.LONG_CONTEXT

    def test_exactly_at_threshold_is_standard(self):
        # Uses strict > in the source, so exactly-at-threshold stays STANDARD.
        assert _resolve_tier(LONG_CONTEXT_THRESHOLD) == PricingTier.STANDARD


# --- track_tokens (sync) -----------------------------------------------------

class TestTrackTokensSync:
    def test_wrapped_function_returns_original_result(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="test.sync", model_name="gemini-2.5-flash", sink=sink)
        def call():
            return fake_gemini_response()

        result = call()
        assert hasattr(result, "usage_metadata")

    def test_logs_one_record_per_call(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="test.sync", model_name="gemini-2.5-flash", sink=sink)
        def call():
            return fake_gemini_response(input_tokens=300, output_tokens=60)

        call()
        assert len(sink.records) == 1
        assert sink.records[0].input_tokens == 300
        assert sink.records[0].output_tokens == 60

    def test_multiple_calls_log_multiple_records(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="test.sync", model_name="gemini-2.5-flash", sink=sink)
        def call():
            return fake_gemini_response()

        call()
        call()
        call()
        assert len(sink.records) == 3

    def test_endpoint_name_and_model_name_recorded_correctly(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="acme.chat.answer", model_name="gemini-2.5-pro", sink=sink)
        def call():
            return fake_gemini_response()

        call()
        assert sink.records[0].endpoint_name == "acme.chat.answer"
        assert sink.records[0].model_name == "gemini-2.5-pro"

    def test_cache_hit_true_when_cached_tokens_present(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="test", model_name="gemini-2.5-flash", sink=sink)
        def call():
            return fake_gemini_response(cached_tokens=500)

        call()
        assert sink.records[0].cache_hit is True

    def test_cache_hit_false_when_no_cached_tokens(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="test", model_name="gemini-2.5-flash", sink=sink)
        def call():
            return fake_gemini_response(cached_tokens=0)

        call()
        assert sink.records[0].cache_hit is False

    def test_long_context_input_gets_long_context_tier(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="test", model_name="gemini-2.5-pro", sink=sink)
        def call():
            return fake_gemini_response(input_tokens=LONG_CONTEXT_THRESHOLD + 1000)

        call()
        assert sink.records[0].pricing_tier == PricingTier.LONG_CONTEXT

    def test_telemetry_failure_does_not_break_caller(self):
        # A response missing usage_metadata should make _log fail
        # internally, but the wrapped function's return value must
        # still come back to the caller uninterrupted.
        sink = FakeSink()

        @track_tokens(endpoint_name="test", model_name="gemini-2.5-flash", sink=sink)
        def call():
            return SimpleNamespace()  # no usage_metadata -> extraction fails

        result = call()  # should NOT raise
        assert result is not None
        assert len(sink.records) == 0  # nothing was logged, but no crash

    def test_provider_defaults_to_gemini(self):
        sink = FakeSink()

        @track_tokens(endpoint_name="test", model_name="gemini-2.5-flash", sink=sink)
        def call():
            return fake_gemini_response()

        call()
        assert sink.records[0].provider == "gemini"

    def test_custom_provider_is_respected(self):
        sink = FakeSink()

        @track_tokens(
            endpoint_name="test",
            model_name="claude-sonnet-5",
            provider=ModelProvider.ANTHROPIC,
            sink=sink,
        )
        def call():
            return fake_gemini_response()

        call()
        assert sink.records[0].provider == "anthropic"

    def test_wrapped_function_receives_args_and_kwargs(self):
        sink = FakeSink()
        received = {}

        @track_tokens(endpoint_name="test", model_name="gemini-2.5-flash", sink=sink)
        def call(prompt, temperature=0.5):
            received["prompt"] = prompt
            received["temperature"] = temperature
            return fake_gemini_response()

        call("hello world", temperature=0.9)
        assert received == {"prompt": "hello world", "temperature": 0.9}


# --- track_tokens (async) -----------------------------------------------------

class TestTrackTokensAsync:
    def test_async_function_is_awaited_and_logged(self):
        # Uses asyncio.run() directly rather than pytest.mark.asyncio,
        # since pytest-asyncio is not a guaranteed dependency here - this
        # keeps the test runnable with plain pytest, no plugin required.
        import asyncio

        sink = FakeSink()

        @track_tokens(endpoint_name="test.async", model_name="gemini-2.5-flash", sink=sink)
        async def call():
            return fake_gemini_response(input_tokens=150, output_tokens=40)

        result = asyncio.run(call())
        assert hasattr(result, "usage_metadata")
        assert len(sink.records) == 1
        assert sink.records[0].input_tokens == 150

    def test_async_telemetry_failure_does_not_break_caller(self):
        import asyncio

        sink = FakeSink()

        @track_tokens(endpoint_name="test.async", model_name="gemini-2.5-flash", sink=sink)
        async def call():
            return SimpleNamespace()  # missing usage_metadata

        result = asyncio.run(call())  # should not raise
        assert result is not None
        assert len(sink.records) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])