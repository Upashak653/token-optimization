"""
Unit tests for token_optimizer.context_optimizer.anthropic_cache.

Written against the FIXED version of annotate_cache_breakpoint — the
original had two real bugs caught while writing these tests:
  1. ContentBlock field was misspelled `is_statis` vs usage `.is_static`
     (AttributeError on any call).
  2. The breakpoint-computation and return logic was nested inside the
     leading for-loop, so the function only ever considered the FIRST
     static block and returned early — a multi-block static run never
     got its tokens summed correctly. Fixed by dedenting that block to
     run after the loop completes.
"""
from types import SimpleNamespace

import pytest

from token_optimizer.context_optimizer.anthropic_cache import (
    MIN_CACHEABLE_TOKENS,
    CacheControlType,
    ContentBlock,
    annotate_cache_breakpoint,
    extract_cache_usage,
    fingerprint_static_prefix,
    should_mark_cacheable,
)


# --- should_mark_cacheable ------------------------------------------------------

class TestShouldMarkCacheable:
    def test_below_minimum_returns_false(self):
        assert should_mark_cacheable(MIN_CACHEABLE_TOKENS - 1) is False

    def test_at_minimum_returns_true(self):
        assert should_mark_cacheable(MIN_CACHEABLE_TOKENS) is True

    def test_above_minimum_returns_true(self):
        assert should_mark_cacheable(MIN_CACHEABLE_TOKENS + 500) is True

    def test_zero_returns_false(self):
        assert should_mark_cacheable(0) is False


# --- annotate_cache_breakpoint --------------------------------------------------

class TestAnnotateCacheBreakpoint:
    def test_leading_static_run_above_threshold_gets_breakpoint(self):
        blocks = [
            ContentBlock(text="A", is_static=True, estimated_tokens=500),
            ContentBlock(text="B", is_static=True, estimated_tokens=600),
            ContentBlock(text="user turn", is_static=False, estimated_tokens=50),
        ]
        result = annotate_cache_breakpoint(blocks)
        assert result.breakpoint_index == 1
        assert result.cacheable_tokens == 1100

    def test_breakpoint_marker_on_correct_block_in_payload(self):
        blocks = [
            ContentBlock(text="A", is_static=True, estimated_tokens=500),
            ContentBlock(text="B", is_static=True, estimated_tokens=600),
            ContentBlock(text="dynamic", is_static=False, estimated_tokens=50),
        ]
        result = annotate_cache_breakpoint(blocks)
        assert "cache_control" not in result.blocks_with_cache_control[0]
        assert result.blocks_with_cache_control[1]["cache_control"] == {
            "type": CacheControlType.EPHEMERAL.value
        }
        assert "cache_control" not in result.blocks_with_cache_control[2]

    def test_static_run_below_threshold_gets_no_breakpoint(self):
        blocks = [ContentBlock(text="small", is_static=True, estimated_tokens=100)]
        result = annotate_cache_breakpoint(blocks)
        assert result.breakpoint_index is None
        assert result.cacheable_tokens == 0

    def test_no_leading_static_blocks_gets_no_breakpoint(self):
        blocks = [ContentBlock(text="dynamic", is_static=False, estimated_tokens=2000)]
        result = annotate_cache_breakpoint(blocks)
        assert result.breakpoint_index is None
        assert result.cacheable_tokens == 0

    def test_empty_blocks_list_returns_no_breakpoint(self):
        result = annotate_cache_breakpoint([])
        assert result.breakpoint_index is None
        assert result.blocks_with_cache_control == []

    def test_dynamic_block_after_static_run_stops_accumulation(self):
        # Static tokens after a dynamic block should NOT count toward
        # the cacheable prefix, even if summing them would cross the
        # threshold — prefix must be contiguous from the start.
        blocks = [
            ContentBlock(text="A", is_static=True, estimated_tokens=100),
            ContentBlock(text="dynamic", is_static=False, estimated_tokens=50),
            ContentBlock(text="B", is_static=True, estimated_tokens=2000),
        ]
        result = annotate_cache_breakpoint(blocks)
        # Leading static run is only block A (100 tokens) - below threshold.
        assert result.breakpoint_index is None
        assert result.cacheable_tokens == 0

    def test_all_static_blocks_all_above_threshold(self):
        blocks = [
            ContentBlock(text="A", is_static=True, estimated_tokens=600),
            ContentBlock(text="B", is_static=True, estimated_tokens=600),
        ]
        result = annotate_cache_breakpoint(blocks)
        assert result.breakpoint_index == 1
        assert result.cacheable_tokens == 1200

    def test_payload_blocks_preserve_original_text_and_order(self):
        blocks = [
            ContentBlock(text="first", is_static=True, estimated_tokens=1200),
            ContentBlock(text="second", is_static=False, estimated_tokens=50),
        ]
        result = annotate_cache_breakpoint(blocks)
        texts = [b["text"] for b in result.blocks_with_cache_control]
        assert texts == ["first", "second"]

    def test_payload_block_count_matches_input_count(self):
        blocks = [
            ContentBlock(text="A", is_static=True, estimated_tokens=1200),
            ContentBlock(text="B", is_static=False, estimated_tokens=50),
            ContentBlock(text="C", is_static=False, estimated_tokens=50),
        ]
        result = annotate_cache_breakpoint(blocks)
        assert len(result.blocks_with_cache_control) == len(blocks)

    def test_single_static_block_exactly_at_threshold(self):
        blocks = [ContentBlock(text="exact", is_static=True, estimated_tokens=MIN_CACHEABLE_TOKENS)]
        result = annotate_cache_breakpoint(blocks)
        assert result.breakpoint_index == 0
        assert result.cacheable_tokens == MIN_CACHEABLE_TOKENS


# --- fingerprint_static_prefix --------------------------------------------------

class TestFingerprintStaticPrefix:
    def test_same_static_content_produces_same_fingerprint(self):
        blocks_a = [
            ContentBlock(text="system prompt text", is_static=True, estimated_tokens=1200),
            ContentBlock(text="dynamic turn 1", is_static=False, estimated_tokens=20),
        ]
        blocks_b = [
            ContentBlock(text="system prompt text", is_static=True, estimated_tokens=1200),
            ContentBlock(text="dynamic turn 2", is_static=False, estimated_tokens=30),
        ]
        # Only the STATIC portion should affect the fingerprint, so
        # differing dynamic text should not change the result.
        assert fingerprint_static_prefix(blocks_a) == fingerprint_static_prefix(blocks_b)

    def test_different_static_content_produces_different_fingerprint(self):
        blocks_a = [ContentBlock(text="prompt A", is_static=True, estimated_tokens=1200)]
        blocks_b = [ContentBlock(text="prompt B", is_static=True, estimated_tokens=1200)]
        assert fingerprint_static_prefix(blocks_a) != fingerprint_static_prefix(blocks_b)

    def test_no_static_blocks_still_returns_a_string(self):
        blocks = [ContentBlock(text="dynamic only", is_static=False, estimated_tokens=50)]
        result = fingerprint_static_prefix(blocks)
        assert isinstance(result, str)
        assert len(result) == 64  # sha256 hex digest length


# --- extract_cache_usage -----------------------------------------------------------

class TestExtractCacheUsage:
    def test_extracts_all_four_fields(self):
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            cache_creation_input_tokens=1200,
            cache_read_input_tokens=800,
        )
        result = extract_cache_usage(usage)
        assert result == {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_creation_tokens": 1200,
            "cache_read_tokens": 800,
        }

    def test_missing_fields_default_to_zero(self):
        usage = SimpleNamespace(input_tokens=100, output_tokens=50)
        result = extract_cache_usage(usage)
        assert result["cache_creation_tokens"] == 0
        assert result["cache_read_tokens"] == 0

    def test_none_valued_fields_default_to_zero(self):
        # getattr(..., 0) or 0 pattern should coerce None to 0 too, not
        # just missing attributes.
        usage = SimpleNamespace(
            input_tokens=100,
            output_tokens=50,
            cache_creation_input_tokens=None,
            cache_read_input_tokens=None,
        )
        result = extract_cache_usage(usage)
        assert result["cache_creation_tokens"] == 0
        assert result["cache_read_tokens"] == 0

    def test_completely_empty_object_returns_all_zeros(self):
        usage = SimpleNamespace()
        result = extract_cache_usage(usage)
        assert result == {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 0,
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])