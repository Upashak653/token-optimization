"""
Unit tests for token_optimizer.context_optimizer.compressor.

Covers split_sentences() in isolation, then SemanticCompressor.compress()
combination behavior: budget respected, importance-driven retention,
original-order reassembly, and edge cases (empty text, budget already
sufficient, zero budget).
"""
import pytest

from token_optimizer.context_optimizer.compressor import (
    CompressionResult,
    SemanticCompressor,
    split_sentences,
)


# --- split_sentences ---------------------------------------------------------

class TestSplitSentences:
    def test_empty_string_returns_empty_list(self):
        assert split_sentences("") == []

    def test_whitespace_only_returns_empty_list(self):
        assert split_sentences("   \n  ") == []

    def test_single_sentence_returns_one_item(self):
        assert split_sentences("Hello there.") == ["Hello there."]

    def test_multiple_sentences_split_correctly(self):
        text = "First sentence. Second sentence. Third sentence."
        result = split_sentences(text)
        assert result == ["First sentence.", "Second sentence.", "Third sentence."]

    def test_question_and_exclamation_marks_split(self):
        text = "Is this real? Yes it is! Confirmed."
        result = split_sentences(text)
        assert len(result) == 3

    def test_quoted_sentence_ending_keeps_quote_attached(self):
        text = 'The customer said: "I did not authorize this." We will investigate.'
        result = split_sentences(text)
        assert result[0] == 'The customer said: "I did not authorize this."'
        assert result[1] == "We will investigate."

    def test_curly_closing_quote_keeps_attached(self):
        text = "She said: \u201cI want a refund.\u201d The team responded quickly."
        result = split_sentences(text)
        assert result[0].endswith("\u201d")
        assert len(result) == 2

    def test_no_sentence_boundary_returns_single_item(self):
        text = "just a fragment with no terminal punctuation"
        assert split_sentences(text) == [text]


# --- SemanticCompressor.compress ---------------------------------------------

class TestSemanticCompressorCompress:
    def setup_method(self):
        self.compressor = SemanticCompressor()

    def test_returns_compression_result(self):
        result = self.compressor.compress("Hello there.", token_budget=100)
        assert isinstance(result, CompressionResult)

    def test_empty_text_returns_empty_result(self):
        result = self.compressor.compress("", token_budget=50)
        assert result.compressed_text == ""
        assert result.retained_sentences == []
        assert result.dropped_sentences == []

    def test_text_already_under_budget_is_unchanged(self):
        text = "Short sentence."
        result = self.compressor.compress(text, token_budget=1000)
        assert result.compressed_text == text
        assert result.dropped_sentences == []

    def test_zero_budget_drops_everything(self):
        text = "First sentence. Second sentence."
        result = self.compressor.compress(text, token_budget=0)
        assert result.compressed_text == ""
        assert result.retained_sentences == []
        assert len(result.dropped_sentences) == 2

    def test_negative_budget_drops_everything(self):
        result = self.compressor.compress("Some sentence here.", token_budget=-5)
        assert result.compressed_text == ""

    def test_compression_reduces_token_count(self):
        text = (
            "Hello, thank you for contacting support today. "
            "Payment amount was $52,000 on 18 Aug 2026. "
            'The customer says: "I did not authorize this transaction." '
            "We appreciate your patience while we look into this."
        )
        result = self.compressor.compress(text, token_budget=30)
        assert result.compressed_tokens < result.original_tokens
        assert result.compressed_tokens <= 30

    def test_boilerplate_dropped_before_fact_dense_sentence(self):
        text = (
            "Hello, thank you for contacting support today. "
            "Payment amount was $52,000 on 18 Aug 2026."
        )
        result = self.compressor.compress(text, token_budget=12)
        # The fact-dense sentence should be prioritized over the greeting.
        assert "Payment amount was $52,000 on 18 Aug 2026." in result.retained_sentences
        assert "Hello, thank you for contacting support today." in result.dropped_sentences

    def test_quoted_statement_is_protected_over_filler(self):
        text = (
            'The customer says: "I did not authorize this transaction." '
            "We appreciate your patience while we look into this."
        )
        result = self.compressor.compress(text, token_budget=15)
        assert any("I did not authorize" in s for s in result.retained_sentences)

    def test_retained_sentences_preserve_original_order(self):
        text = (
            "Payment amount was $52,000. "
            "Hello there. "
            "Account ID: 839291."
        )
        result = self.compressor.compress(text, token_budget=1000)
        # Full text fits budget, so order should exactly match input order.
        assert result.retained_sentences == split_sentences(text)

    def test_retained_and_dropped_cover_all_sentences(self):
        text = "First sentence here. Second sentence here. Third sentence here."
        result = self.compressor.compress(text, token_budget=10)
        total = len(result.retained_sentences) + len(result.dropped_sentences)
        assert total == len(split_sentences(text))

    def test_tokens_saved_matches_difference(self):
        text = (
            "Hello, thank you for contacting support today. "
            "Payment amount was $52,000 on 18 Aug 2026."
        )
        result = self.compressor.compress(text, token_budget=12)
        assert result.tokens_saved == result.original_tokens - result.compressed_tokens

    def test_compression_ratio_pct_zero_when_nothing_dropped(self):
        result = self.compressor.compress("Short sentence.", token_budget=1000)
        assert result.compression_ratio_pct == 0.0

    def test_compression_ratio_pct_positive_when_content_dropped(self):
        text = (
            "Hello, thank you for contacting support today. "
            "Payment amount was $52,000 on 18 Aug 2026."
        )
        result = self.compressor.compress(text, token_budget=12)
        assert result.compression_ratio_pct > 0.0

    def test_custom_token_counter_is_used(self):
        # A counter based on sentence count (not char length) makes the
        # budget math easy to reason about: whole text = 3 "tokens",
        # each individual sentence = 1 "token" (roughly), so budget=2
        # should keep exactly 2 of the 3 sentences.
        counter = lambda text: max(text.count(".") + text.count("!") + text.count("?"), 1)
        compressor = SemanticCompressor(token_counter=counter)
        text = "First sentence here. Second sentence here. Third sentence here."
        result = compressor.compress(text, token_budget=2)
        assert len(result.retained_sentences) == 2

    def test_original_text_field_is_unmodified_input(self):
        text = "Some sentence. Another sentence."
        result = self.compressor.compress(text, token_budget=5)
        assert result.original_text == text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])