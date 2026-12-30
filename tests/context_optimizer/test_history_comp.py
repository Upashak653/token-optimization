"""
Regression tests for the history-compression negative-compression bug
found via data-driven testing (a multi-turn SAP conversation).

Bug: /v1/history/condense's fixed summary_target_tokens default (200)
silently produced NEGATIVE compression whenever the actual older-turn
content was already smaller than that fixed target. SemanticCompressor's
"already fits, don't touch it" shortcut returned the full original text
unchanged, and history_compressor's "[Conversation summary of N earlier
turns]:" wrapping prefix then added tokens ON TOP of the uncompressed
text -- tokens_saved came out as 0 (or would go negative on an even
shorter conversation), which is strictly worse than not summarizing at
all.

Fix: compute the summarization target as a RATIO of the actual older-
turn token count (default 40%) rather than a fixed constant, so genuine
compression is always forced regardless of how long or short the real
conversation happens to be. A fixed summary_target_tokens is still
supported for callers who want an exact value.

These tests exercise the same auto-ratio logic that lives in
api/main.py's history_condense endpoint, reimplemented here in
isolation so it's testable without spinning up the FastAPI app.
"""
import pytest

from token_optimizer.context_optimizer.compressor import SemanticCompressor
from token_optimizer.context_optimizer.history_compressor import Turn, condense_history


def compute_auto_target_tokens(
    turns: list[Turn], keep_recent: int, ratio: float = 0.4, floor: int = 20
) -> int:
    """Mirrors api/main.py's history_condense auto-target computation."""
    older_turns = turns[:-keep_recent] if keep_recent > 0 else turns
    older_tokens_estimate = sum(
        t.token_count or max(len(t.content) // 4, 1) for t in older_turns
    )
    return max(int(older_tokens_estimate * ratio), floor)


def make_summarize_fn(target_tokens: int):
    def _summarize(turns: list[Turn]) -> str:
        compressor = SemanticCompressor()
        combined = " ".join(t.content for t in turns)
        result = compressor.compress(combined, token_budget=target_tokens)
        return result.compressed_text

    return _summarize


# Synthetic conversation content, modeled on a SAP requirements
# discussion (region-wise profitability reporting).
REAL_CONVERSATION_TURNS = [
    Turn(role="user", content="We need to analyze profitability at region level but there is no standard SAP report for this."),
    Turn(role="assistant", content="Understood. I will propose a custom report, transaction ZCO_REGION_PROFITABILITY, pulling from VBRK and VBRP tables."),
    Turn(role="user", content="What selection fields should it have?"),
    Turn(role="assistant", content="Company Code as mandatory single selection, Plant and Profit Center as optional multi-select, and Period plus Fiscal Year as mandatory."),
    Turn(role="user", content="How should period and fiscal year be converted internally?"),
    Turn(role="assistant", content="The system converts period and fiscal year into a from/to date range in VBRK-FKDAT, filtered by posting status VBRK-RFBSK equals C."),
    Turn(role="user", content="How does the system derive Partner Function and Sales Person for COPA?"),
]


class TestFixedTargetBugReproduction:
    """Reproduces the ORIGINAL bug with a fixed target, to document what
    was actually happening before the fix."""

    def test_fixed_target_larger_than_content_produces_zero_or_negative_savings(self):
        keep_recent = 2
        # The original bug: a fixed target (200) larger than the actual
        # combined older-turn content (~108 tokens estimated).
        summarize_fn = make_summarize_fn(200)
        result = condense_history(
            REAL_CONVERSATION_TURNS,
            keep_recent=keep_recent,
            condense_threshold_tokens=50,
            summarize_fn=summarize_fn,
        )
        # This is the bug being documented, not asserted as desired
        # behavior -- tokens_saved floors at 0 via max(...) in
        # CondensedHistory, but the underlying summary text is NOT
        # actually compressed (verified below).
        assert result.tokens_saved <= 5, (
            "Expected near-zero savings with the old fixed oversized "
            "target, confirming the bug reproduces as documented."
        )


class TestAutoRatioFix:
    """The actual fix: target computed as a ratio of real content size."""

    def test_auto_target_is_smaller_than_actual_content(self):
        target = compute_auto_target_tokens(REAL_CONVERSATION_TURNS, keep_recent=2)
        older_turns = REAL_CONVERSATION_TURNS[:-2]
        actual_tokens = sum(max(len(t.content) // 4, 1) for t in older_turns)
        assert target < actual_tokens, (
            "Auto-computed target must be smaller than the actual "
            "content size, or no real compression can happen."
        )

    def test_auto_ratio_produces_positive_real_savings(self):
        keep_recent = 2
        target = compute_auto_target_tokens(REAL_CONVERSATION_TURNS, keep_recent=keep_recent)
        summarize_fn = make_summarize_fn(target)

        result = condense_history(
            REAL_CONVERSATION_TURNS,
            keep_recent=keep_recent,
            condense_threshold_tokens=50,
            summarize_fn=summarize_fn,
        )

        assert result.tokens_saved > 20, (
            "REGRESSION: the auto-ratio fix should produce meaningful "
            "real savings on this exact conversation, not near-zero "
            "savings like the original fixed-target bug."
        )

    def test_default_ratio_is_point_four(self):
        turns = [Turn(role="user", content="x" * 400)]  # ~100 tokens
        target = compute_auto_target_tokens(turns, keep_recent=0, ratio=0.4)
        assert target == 40

    def test_custom_ratio_is_respected(self):
        turns = [Turn(role="user", content="x" * 400)]  # ~100 tokens
        target = compute_auto_target_tokens(turns, keep_recent=0, ratio=0.6)
        assert target == 60

    def test_floor_prevents_target_from_reaching_zero_on_tiny_history(self):
        turns = [Turn(role="user", content="hi")]  # tiny content
        target = compute_auto_target_tokens(turns, keep_recent=0, ratio=0.4, floor=20)
        assert target == 20

    def test_scales_correctly_with_conversation_length(self):
        # A longer conversation should get a proportionally larger
        # target than a shorter one -- confirms the fix genuinely
        # adapts to content size rather than using another fixed value.
        short_turns = [Turn(role="user", content="Short question here.")]
        long_turns = [Turn(role="user", content="A much longer question " * 20)]

        short_target = compute_auto_target_tokens(short_turns, keep_recent=0)
        long_target = compute_auto_target_tokens(long_turns, keep_recent=0)

        assert long_target > short_target


class TestNoNegativeCompressionRegressionGuard:
    """General guard: for a range of realistic conversation sizes, the
    auto-ratio approach should never produce zero or negative savings
    once there are older turns to condense at all."""

    @pytest.mark.parametrize("repeat_count", [1, 3, 5, 10])
    def test_various_conversation_lengths_always_produce_real_savings(self, repeat_count):
        turns = REAL_CONVERSATION_TURNS[:-2] * repeat_count + REAL_CONVERSATION_TURNS[-2:]
        keep_recent = 2
        target = compute_auto_target_tokens(turns, keep_recent=keep_recent)
        summarize_fn = make_summarize_fn(target)

        result = condense_history(
            turns, keep_recent=keep_recent, condense_threshold_tokens=50, summarize_fn=summarize_fn
        )

        assert result.tokens_saved > 0, (
            f"Zero or negative savings at repeat_count={repeat_count} -- "
            "the auto-ratio fix should never regress to the original bug."
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])