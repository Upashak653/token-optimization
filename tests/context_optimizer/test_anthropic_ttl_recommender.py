"""
Unit tests for token_optimizer.context_optimizer.anthropic_ttl_recommender.

Test scenarios mirror real Anthropic pricing shape confirmed via current
research (Aug 2026): 5-min write ~1.25x, 1-hour write ~2x, read ~0.1x --
and the real-world pattern documented by multiple independent sources of
long/sparse sessions getting silently more expensive after Anthropic's
March 2026 default TTL change from 60min to 5min.
"""
import pytest

from token_optimizer.context_optimizer.anthropic_ttl_recommender import (
    CacheTTLTier,
    TTLRecommendation,
    recommend_cache_ttl,
)


class TestRecommendCacheTtl:
    def test_short_burst_session_recommends_five_minute(self):
        result = recommend_cache_ttl(session_duration_minutes=4, expected_call_count=3)
        assert result.recommended_tier == CacheTTLTier.FIVE_MINUTE

    def test_long_session_recommends_one_hour(self):
        result = recommend_cache_ttl(session_duration_minutes=45, expected_call_count=10)
        assert result.recommended_tier == CacheTTLTier.ONE_HOUR

    def test_sparse_long_session_recommends_one_hour(self):
        # Few calls but spread across a long duration -- exactly the
        # real-world pattern that got silently more expensive after
        # Anthropic's TTL default change.
        result = recommend_cache_ttl(session_duration_minutes=90, expected_call_count=5)
        assert result.recommended_tier == CacheTTLTier.ONE_HOUR

    def test_very_short_single_call_recommends_five_minute(self):
        result = recommend_cache_ttl(session_duration_minutes=1, expected_call_count=1)
        assert result.recommended_tier == CacheTTLTier.FIVE_MINUTE

    def test_returns_both_estimated_costs(self):
        result = recommend_cache_ttl(session_duration_minutes=10, expected_call_count=5)
        assert result.estimated_cost_5min > 0
        assert result.estimated_cost_1hour > 0

    def test_reason_mentions_actual_numbers(self):
        result = recommend_cache_ttl(session_duration_minutes=45, expected_call_count=10)
        assert "est." in result.reason

    def test_zero_duration_raises_value_error(self):
        with pytest.raises(ValueError):
            recommend_cache_ttl(session_duration_minutes=0, expected_call_count=5)

    def test_negative_duration_raises_value_error(self):
        with pytest.raises(ValueError):
            recommend_cache_ttl(session_duration_minutes=-5, expected_call_count=5)

    def test_negative_call_count_raises_value_error(self):
        with pytest.raises(ValueError):
            recommend_cache_ttl(session_duration_minutes=10, expected_call_count=-1)

    def test_zero_calls_still_returns_a_recommendation(self):
        # Degenerate but valid: a cache with no reads yet, just the
        # write cost comparison.
        result = recommend_cache_ttl(session_duration_minutes=10, expected_call_count=0)
        assert isinstance(result, TTLRecommendation)

    def test_custom_pricing_multipliers_are_respected(self):
        default_result = recommend_cache_ttl(session_duration_minutes=10, expected_call_count=5)
        custom_result = recommend_cache_ttl(
            session_duration_minutes=10,
            expected_call_count=5,
            five_min_write_multiplier=1.0,  # cheaper than default 1.25
        )
        assert custom_result.estimated_cost_5min < default_result.estimated_cost_5min

    def test_exactly_five_minutes_uses_one_write_window(self):
        result = recommend_cache_ttl(session_duration_minutes=5, expected_call_count=1)
        # 1 window * 1.25 + 1 * 0.1 = 1.35
        assert result.estimated_cost_5min == pytest.approx(1.35, abs=1e-6)

    def test_exactly_one_hour_uses_one_write_for_hourly_tier(self):
        result = recommend_cache_ttl(session_duration_minutes=60, expected_call_count=1)
        # 1 write * 2.0 + 1 * 0.1 = 2.1
        assert result.estimated_cost_1hour == pytest.approx(2.1, abs=1e-6)

    def test_returns_ttl_recommendation_instance(self):
        result = recommend_cache_ttl(session_duration_minutes=10, expected_call_count=5)
        assert isinstance(result, TTLRecommendation)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])