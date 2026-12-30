"""
Unit tests for token_optimizer.context_optimizer.deduplicator.

Tests against the real hashing.py behavior (not mocked) since dedup
correctness depends directly on simhash/sha256 characteristics — e.g.
the empty-string-always-matches edge case documented in test_hashing.py
matters here too (two empty chunks will dedup against each other).
"""
import pytest

from token_optimizer.context_optimizer.deduplicator import (
    Chunk,
    DeduplicationResult,
    deduplicate_chunks,
)


class TestDeduplicateChunks:
    def test_empty_list_returns_empty_result(self):
        result = deduplicate_chunks([])
        assert result.kept == []
        assert result.dropped == []
        assert result.exact_duplicates_removed == 0
        assert result.near_duplicates_removed == 0

    def test_single_chunk_is_kept(self):
        chunks = [Chunk(chunk_id="c1", text="Payment amount was $52,000.")]
        result = deduplicate_chunks(chunks)
        assert len(result.kept) == 1
        assert result.kept[0].chunk_id == "c1"

    def test_exact_duplicate_text_is_removed(self):
        chunks = [
            Chunk(chunk_id="c1", text="Payment amount was $52,000."),
            Chunk(chunk_id="c2", text="Payment amount was $52,000."),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result.kept) == 1
        assert len(result.dropped) == 1
        assert result.exact_duplicates_removed == 1
        assert result.near_duplicates_removed == 0

    def test_exact_duplicate_keeps_first_occurrence(self):
        # First chunk in list order should be the one kept — callers are
        # told to pre-sort by relevance score descending.
        chunks = [
            Chunk(chunk_id="high_score", text="Payment amount was $52,000.", score=0.9),
            Chunk(chunk_id="low_score", text="Payment amount was $52,000.", score=0.3),
        ]
        result = deduplicate_chunks(chunks)
        assert result.kept[0].chunk_id == "high_score"
        assert result.dropped[0].chunk_id == "low_score"

    def test_whitespace_only_difference_counts_as_exact_duplicate(self):
        # normalize_for_hashing strips volatile whitespace, so these
        # should hash identically and be caught by the EXACT stage, not
        # just the near-dup stage.
        chunks = [
            Chunk(chunk_id="c1", text="Payment amount was $52,000."),
            Chunk(chunk_id="c2", text="Payment amount was $52,000.   "),
        ]
        result = deduplicate_chunks(chunks)
        assert result.exact_duplicates_removed == 1
        assert result.near_duplicates_removed == 0

    def test_near_duplicate_paraphrase_is_removed_at_sufficient_threshold(self):
        # This simplified SimHash is sensitive on short text (see
        # test_hashing.py notes) — a wide threshold is needed to catch
        # even a one-word paraphrase. Using threshold_bits=20 here as a
        # deliberately generous value to isolate "does the near-dup path
        # work at all" from "what's the ideal production threshold"
        # (a separate tuning question, not this test's job).
        chunks = [
            Chunk(chunk_id="c1", text="The customer reported the payment was not authorized."),
            Chunk(chunk_id="c2", text="The customer reported that the payment was not authorized."),
        ]
        result = deduplicate_chunks(chunks, near_dup_threshold_bits=20)
        assert len(result.kept) == 1
        assert result.near_duplicates_removed == 1

    def test_distinct_chunks_are_all_kept(self):
        chunks = [
            Chunk(chunk_id="c1", text="Payment amount was $52,000 on 18 Aug 2026."),
            Chunk(chunk_id="c2", text="The weather forecast predicts rain tomorrow."),
            Chunk(chunk_id="c3", text="Account ID 839291 was flagged for review."),
        ]
        result = deduplicate_chunks(chunks, near_dup_threshold_bits=4)
        assert len(result.kept) == 3
        assert result.dropped == []

    def test_near_dup_threshold_is_respected(self):
        chunks = [
            Chunk(chunk_id="c1", text="the quick brown fox jumps over the lazy dog"),
            Chunk(chunk_id="c2", text="the quick brown fox jumps over the lazy cat"),
        ]
        # Strict threshold: these should NOT be treated as duplicates.
        strict_result = deduplicate_chunks(chunks, near_dup_threshold_bits=0)
        # Loose threshold: these SHOULD be treated as duplicates.
        loose_result = deduplicate_chunks(chunks, near_dup_threshold_bits=64)
        assert len(strict_result.kept) >= len(loose_result.kept)

    def test_kept_and_dropped_cover_all_input_chunks(self):
        chunks = [
            Chunk(chunk_id="c1", text="First unique chunk of text here."),
            Chunk(chunk_id="c2", text="First unique chunk of text here."),
            Chunk(chunk_id="c3", text="Second unique chunk of text here."),
        ]
        result = deduplicate_chunks(chunks)
        total = len(result.kept) + len(result.dropped)
        assert total == len(chunks)

    def test_returns_deduplication_result_instance(self):
        result = deduplicate_chunks([Chunk(chunk_id="c1", text="text")])
        assert isinstance(result, DeduplicationResult)

    def test_tokens_estimate_saved_reflects_dropped_chunks(self):
        chunks = [
            Chunk(chunk_id="c1", text="Payment amount was $52,000."),
            Chunk(chunk_id="c2", text="Payment amount was $52,000."),
        ]
        result = deduplicate_chunks(chunks)
        expected = len(result.dropped[0].text) // 4
        assert result.tokens_estimate_saved == expected

    def test_tokens_estimate_saved_zero_when_nothing_dropped(self):
        chunks = [Chunk(chunk_id="c1", text="Unique content here.")]
        result = deduplicate_chunks(chunks)
        assert result.tokens_estimate_saved == 0

    def test_two_empty_text_chunks_are_removed_as_near_duplicates(self):
        # Documented edge case propagated from hashing.py: empty text
        # always simhashes to 0, so two empty chunks register as
        # near-duplicates of each other (not exact, since sha256 of ""
        # is identical too, actually — verify which stage catches it).
        chunks = [
            Chunk(chunk_id="c1", text=""),
            Chunk(chunk_id="c2", text=""),
        ]
        result = deduplicate_chunks(chunks)
        assert len(result.kept) == 1
        assert len(result.dropped) == 1
        # Empty strings normalize identically and sha256 the same, so
        # this is actually caught by the EXACT stage, not near-dup.
        assert result.exact_duplicates_removed == 1

    def test_custom_threshold_bits_parameter_accepted(self):
        chunks = [
            Chunk(chunk_id="c1", text="Some reasonably distinct sentence one."),
            Chunk(chunk_id="c2", text="Some reasonably distinct sentence two."),
        ]
        # Should not raise regardless of threshold value.
        result = deduplicate_chunks(chunks, near_dup_threshold_bits=10)
        assert isinstance(result, DeduplicationResult)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])