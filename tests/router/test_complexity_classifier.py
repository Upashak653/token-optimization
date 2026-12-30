"""
Unit tests for token_optimizer.router.complexity_classifier.

Includes a regression test for a real regex bug found and fixed while
writing these tests: the original "analyze/analyzing" pattern used a
character class [e|ing] instead of alternation (e|ing), so it silently
failed to match "analyzing" (only matched "analyze" by coincidence,
since 'e' happened to be one of the characters in the class).
"""
import pytest

from token_optimizer.router.complexity_classifier import (
    ComplexityTier,
    RoutingDecision,
    classify_complexity,
)


class TestClassifyComplexity:
    def test_complex_signal_word_routes_to_complex(self):
        result = classify_complexity("Please review this legal contract")
        assert result.tier == ComplexityTier.COMPLEX

    def test_simple_signal_word_routes_to_simple(self):
        result = classify_complexity("Classify this support ticket")
        assert result.tier == ComplexityTier.SIMPLE

    def test_no_signal_routes_to_moderate(self):
        result = classify_complexity("Tell me about the weather")
        assert result.tier == ComplexityTier.MODERATE

    def test_analyzing_is_detected_as_complex(self):
        # Regression test for the character-class regex bug: "analyzing"
        # (the -ing form) must be detected, not just "analyze".
        result = classify_complexity("I need help analyzing this dataset")
        assert result.tier == ComplexityTier.COMPLEX

    def test_analyze_is_detected_as_complex(self):
        result = classify_complexity("Please analyze the quarterly results")
        assert result.tier == ComplexityTier.COMPLEX

    def test_large_context_alone_forces_complex(self):
        # Even with completely neutral phrasing, large context should
        # force COMPLEX per the module's stated design.
        result = classify_complexity("summarize this", context_token_count=25_000)
        assert result.tier == ComplexityTier.COMPLEX

    def test_small_context_does_not_force_complex(self):
        result = classify_complexity("tell me about this", context_token_count=5_000)
        assert result.tier == ComplexityTier.MODERATE

    def test_context_threshold_boundary_at_20000_is_not_large(self):
        # Source uses strict >, so exactly 20,000 should NOT trigger the
        # large-context override.
        result = classify_complexity("neutral phrasing here", context_token_count=20_000)
        assert result.tier == ComplexityTier.MODERATE

    def test_context_threshold_just_above_20000_is_large(self):
        result = classify_complexity("neutral phrasing here", context_token_count=20_001)
        assert result.tier == ComplexityTier.COMPLEX

    def test_complex_signal_overrides_simple_signal(self):
        # A query matching both a complex and simple pattern should lean
        # complex — complex_hits > 0 short-circuits before the simple
        # branch is even checked.
        text = "classify and analyze this legal document"
        result = classify_complexity(text)
        assert result.tier == ComplexityTier.COMPLEX

    def test_recommended_model_matches_tier(self):
        simple = classify_complexity("classify this")
        complex_result = classify_complexity("debug this architecture")
        assert simple.recommended_model == "gemini-2.5-flash"
        assert complex_result.recommended_model == "gemini-2.5-pro"

    def test_reason_mentions_signal_count_for_complex(self):
        result = classify_complexity("please debug this contract")
        assert "signal" in result.reason

    def test_reason_mentions_context_size_for_large_context_override(self):
        result = classify_complexity("neutral text", context_token_count=30_000)
        assert "30,000" in result.reason or "large context" in result.reason

    def test_reason_for_moderate_mentions_no_strong_signal(self):
        result = classify_complexity("hello there")
        assert "no strong signal" in result.reason

    def test_returns_routing_decision_instance(self):
        result = classify_complexity("hello")
        assert isinstance(result, RoutingDecision)

    def test_is_case_insensitive(self):
        result = classify_complexity("ANALYZE THIS CONTRACT")
        assert result.tier == ComplexityTier.COMPLEX

    def test_step_by_step_with_hyphen_matches(self):
        result = classify_complexity("walk through this step-by-step")
        assert result.tier == ComplexityTier.COMPLEX

    def test_step_by_step_with_space_matches(self):
        result = classify_complexity("walk through this step by step")
        assert result.tier == ComplexityTier.COMPLEX

    def test_empty_query_with_zero_context_is_moderate(self):
        result = classify_complexity("")
        assert result.tier == ComplexityTier.MODERATE


if __name__ == "__main__":
    pytest.main([__file__, "-v"])