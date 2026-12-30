"""
Unit tests for token_optimizer.context_optimizer.llmlingua_compressor.

The real llmlingua.PromptCompressor requires downloading a ~500MB-1GB
model, so tests inject a fake compressor via monkeypatching
LLMLinguaCompressor._compressor directly (same pattern as
inject_reranker in reranker.py, adapted since this module doesn't have
its own factory helper) -- verifies the wrapping/shortcut logic without
ever touching the real model.
"""
import pytest

from token_optimizer.context_optimizer.llmlingua_compressor import (
    LLMLinguaCompressor,
)


class FakePromptCompressor:
    """Deterministic fake matching llmlingua.PromptCompressor's
    compress_prompt() return shape: a dict with 'compressed_prompt'."""

    def __init__(self, compressed_text: str = "compressed output"):
        self._compressed_text = compressed_text
        self.received_calls: list[dict] = []

    def compress_prompt(self, text: str, *, rate: float) -> dict:
        self.received_calls.append({"text": text, "rate": rate})
        return {"compressed_prompt": self._compressed_text}


def make_injected_compressor(fake: FakePromptCompressor) -> LLMLinguaCompressor:
    compressor = LLMLinguaCompressor()
    compressor._compressor = fake
    return compressor


# --- shortcut paths (no model needed) -------------------------------------------

class TestCompressShortcutPaths:
    def test_empty_text_returns_empty_result(self):
        c = LLMLinguaCompressor()
        result = c.compress("", token_budget=50)
        assert result.compressed_text == ""
        assert result.retained_sentences == []

    def test_whitespace_only_text_returns_empty_result(self):
        c = LLMLinguaCompressor()
        result = c.compress("   ", token_budget=50)
        assert result.compressed_text == ""

    def test_zero_budget_drops_everything(self):
        c = LLMLinguaCompressor()
        result = c.compress("Some text here.", token_budget=0)
        assert result.compressed_text == ""
        assert result.dropped_sentences == ["Some text here."]

    def test_negative_budget_drops_everything(self):
        c = LLMLinguaCompressor()
        result = c.compress("Some text here.", token_budget=-5)
        assert result.compressed_text == ""

    def test_text_already_under_budget_is_unchanged(self):
        c = LLMLinguaCompressor()
        text = "Short text."
        result = c.compress(text, token_budget=1000)
        assert result.compressed_text == text
        assert result.dropped_sentences == []

    def test_already_fits_does_not_trigger_model_load(self):
        c = LLMLinguaCompressor()
        c.compress("Short text.", token_budget=1000)
        assert c._compressor is None

    def test_empty_text_does_not_trigger_model_load(self):
        c = LLMLinguaCompressor()
        c.compress("", token_budget=50)
        assert c._compressor is None

    def test_zero_budget_does_not_trigger_model_load(self):
        c = LLMLinguaCompressor()
        c.compress("Some text.", token_budget=0)
        assert c._compressor is None


# --- actual compression path (fake model injected) -------------------------------

class TestCompressWithInjectedModel:
    def test_calls_compress_prompt_with_original_text(self):
        fake = FakePromptCompressor()
        c = make_injected_compressor(fake)
        long_text = "word " * 200  # ~250 tokens at char/4 estimate
        c.compress(long_text, token_budget=50)
        assert fake.received_calls[0]["text"] == long_text

    def test_rate_is_computed_from_budget_over_original_tokens(self):
        fake = FakePromptCompressor()
        c = make_injected_compressor(fake)
        text = "word " * 200  # DEFAULT_TOKEN_ESTIMATOR: len//4
        original_tokens = c.token_counter(text)
        budget = 50
        c.compress(text, token_budget=budget)
        expected_rate = budget / original_tokens
        assert fake.received_calls[0]["rate"] == pytest.approx(expected_rate, abs=0.01)

    def test_rate_is_clamped_to_minimum_005(self):
        fake = FakePromptCompressor()
        c = make_injected_compressor(fake)
        # Extremely small budget relative to text -> rate would compute
        # far below 0.05 without clamping.
        long_text = "word " * 10_000
        c.compress(long_text, token_budget=1)
        assert fake.received_calls[0]["rate"] >= 0.05

    def test_returns_compressed_text_from_model_output(self):
        fake = FakePromptCompressor(compressed_text="the shortened version")
        c = make_injected_compressor(fake)
        long_text = "word " * 200
        result = c.compress(long_text, token_budget=50)
        assert result.compressed_text == "the shortened version"

    def test_compressed_tokens_reflects_actual_output_length(self):
        fake = FakePromptCompressor(compressed_text="short")
        c = make_injected_compressor(fake)
        long_text = "word " * 200
        result = c.compress(long_text, token_budget=50)
        assert result.compressed_tokens == c.token_counter("short")

    def test_original_tokens_reflects_input_length(self):
        fake = FakePromptCompressor()
        c = make_injected_compressor(fake)
        long_text = "word " * 200
        result = c.compress(long_text, token_budget=50)
        assert result.original_tokens == c.token_counter(long_text)

    def test_compressed_text_reported_as_single_retained_sentence(self):
        # LLMLingua-2 compresses at token level, not sentence level, so
        # sentence-boundary tracking (unlike SemanticCompressor) isn't
        # meaningful here -- the whole compressed output is reported as
        # one retained "sentence" rather than falsely implying
        # sentence-level granularity.
        fake = FakePromptCompressor(compressed_text="the shortened version")
        c = make_injected_compressor(fake)
        long_text = "word " * 200
        result = c.compress(long_text, token_budget=50)
        assert result.retained_sentences == ["the shortened version"]
        assert result.dropped_sentences == []

    def test_empty_compressed_output_gives_empty_retained_sentences(self):
        fake = FakePromptCompressor(compressed_text="")
        c = make_injected_compressor(fake)
        long_text = "word " * 200
        result = c.compress(long_text, token_budget=50)
        assert result.retained_sentences == []

    def test_tokens_saved_reflects_real_reduction(self):
        fake = FakePromptCompressor(compressed_text="short")
        c = make_injected_compressor(fake)
        long_text = "word " * 200
        result = c.compress(long_text, token_budget=50)
        assert result.tokens_saved > 0
        assert result.tokens_saved == result.original_tokens - result.compressed_tokens


# --- custom model_name / token_counter --------------------------------------------

class TestLLMLinguaCompressorCustomization:
    def test_default_model_name_is_set(self):
        c = LLMLinguaCompressor()
        assert c.model_name == "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"

    def test_custom_model_name_is_respected(self):
        c = LLMLinguaCompressor(model_name="custom/model-checkpoint")
        assert c.model_name == "custom/model-checkpoint"

    def test_custom_token_counter_is_used(self):
        fake = FakePromptCompressor(compressed_text="x")
        counter = lambda text: 1000  # absurd fixed counter to make the effect obvious
        c = LLMLinguaCompressor(token_counter=counter)
        c._compressor = fake
        result = c.compress("word " * 200, token_budget=50)
        assert result.original_tokens == 1000

    def test_construction_does_not_load_model(self):
        c = LLMLinguaCompressor()
        assert c._compressor is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])