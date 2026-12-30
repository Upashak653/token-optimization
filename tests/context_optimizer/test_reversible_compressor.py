"""
Unit tests for token_optimizer.context_optimizer.reversible_compressor.
"""
import pytest

from token_optimizer.context_optimizer.reversible_compressor import (
    InMemoryOriginalsStore,
    ReversibleCompressionResult,
    ReversibleCompressor,
)


class TestInMemoryOriginalsStore:
    def test_put_then_get_returns_stored_value(self):
        store = InMemoryOriginalsStore()
        store.put("id1", "original text")
        assert store.get("id1") == "original text"

    def test_get_unknown_id_returns_none(self):
        store = InMemoryOriginalsStore()
        assert store.get("nonexistent") is None

    def test_put_overwrites_existing_id(self):
        store = InMemoryOriginalsStore()
        store.put("id1", "first")
        store.put("id1", "second")
        assert store.get("id1") == "second"


class TestReversibleCompressor:
    def setup_method(self):
        self.rc = ReversibleCompressor()

    def test_returns_reversible_compression_result(self):
        result = self.rc.compress("Some text here.", token_budget=100)
        assert isinstance(result, ReversibleCompressionResult)

    def test_every_call_gets_a_unique_retrieval_id(self):
        r1 = self.rc.compress("Text one.", token_budget=100)
        r2 = self.rc.compress("Text two.", token_budget=100)
        assert r1.retrieval_id != r2.retrieval_id

    def test_original_is_retrievable_by_id(self):
        text = "Hello, thank you for contacting support. Payment was $52,000 on 18 Aug 2026."
        result = self.rc.compress(text, token_budget=10)
        original = self.rc.retrieve_original(result.retrieval_id)
        assert original == text

    def test_original_is_full_text_even_when_heavily_compressed(self):
        text = "Sentence one is filler. Sentence two has $52,000 in it. Sentence three is also filler."
        result = self.rc.compress(text, token_budget=5)
        original = self.rc.retrieve_original(result.retrieval_id)
        assert original == text
        assert len(result.compressed_text) < len(original)

    def test_unknown_retrieval_id_returns_none(self):
        assert self.rc.retrieve_original("never-compressed-this-id") is None

    def test_compression_stats_match_underlying_compressor(self):
        text = "Hello, thank you for contacting support today. Payment amount was $52,000 on 18 Aug 2026."
        result = self.rc.compress(text, token_budget=15)
        assert result.original_tokens > result.compressed_tokens
        assert result.tokens_saved == result.original_tokens - result.compressed_tokens

    def test_custom_store_is_used(self):
        custom_store = InMemoryOriginalsStore()
        rc = ReversibleCompressor(store=custom_store)
        result = rc.compress("Some text.", token_budget=100)
        assert custom_store.get(result.retrieval_id) == "Some text."

    def test_two_compressors_with_separate_stores_do_not_share_state(self):
        rc1 = ReversibleCompressor(store=InMemoryOriginalsStore())
        rc2 = ReversibleCompressor(store=InMemoryOriginalsStore())
        result1 = rc1.compress("Text in compressor 1.", token_budget=100)
        assert rc2.retrieve_original(result1.retrieval_id) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])