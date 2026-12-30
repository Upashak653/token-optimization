"""
Unit tests for token_optimizer.router.semantic_cache.

Uses a fake embed_fn that maps known strings to hand-picked vectors, so
similarity behavior is fully deterministic and controllable in tests —
no real embedding model needed.
"""
import time

import pytest

from token_optimizer.router.semantic_cache import CacheEntry, SemanticCache, cosine_similarity


# --- cosine_similarity ---------------------------------------------------------

class TestCosineSimilarity:
    def test_identical_vectors_have_similarity_one(self):
        v = [1.0, 2.0, 3.0]
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_orthogonal_vectors_have_similarity_zero(self):
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_opposite_vectors_have_similarity_negative_one(self):
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)

    def test_mismatched_dimensions_raises(self):
        with pytest.raises(ValueError):
            cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])

    def test_zero_vector_returns_zero_not_divide_by_zero_error(self):
        assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0

    def test_both_zero_vectors_returns_zero(self):
        assert cosine_similarity([0.0, 0.0], [0.0, 0.0]) == 0.0


# --- CacheEntry ------------------------------------------------------------------

class TestCacheEntry:
    def test_fresh_entry_is_not_expired(self):
        entry = CacheEntry(query_text="q", embedding=[1.0], response_text="r", ttl_seconds=3600)
        assert entry.is_expired is False

    def test_entry_past_ttl_is_expired(self):
        entry = CacheEntry(
            query_text="q",
            embedding=[1.0],
            response_text="r",
            created_at=time.monotonic() - 100,
            ttl_seconds=10,
        )
        assert entry.is_expired is True


# --- SemanticCache ----------------------------------------------------------------

def make_embed_fn(vectors: dict[str, list[float]]):
    """Fake embed_fn: exact string lookup with a default fallback vector
    for anything not explicitly registered."""
    default = [0.0, 0.0, 1.0]

    def embed_fn(text: str) -> list[float]:
        return vectors.get(text, default)

    return embed_fn


class TestSemanticCacheGetPut:
    def test_get_on_empty_cache_returns_none(self):
        cache = SemanticCache(embed_fn=make_embed_fn({}))
        assert cache.get("anything") is None

    def test_put_then_get_identical_query_hits(self):
        embed_fn = make_embed_fn({"what is the refund policy": [1.0, 0.0, 0.0]})
        cache = SemanticCache(embed_fn=embed_fn)
        cache.put("what is the refund policy", "30 days, no questions asked")
        result = cache.get("what is the refund policy")
        assert result == "30 days, no questions asked"

    def test_similar_query_above_threshold_hits(self):
        embed_fn = make_embed_fn({
            "what is the refund policy": [1.0, 0.0, 0.0],
            "tell me about refunds": [0.99, 0.01, 0.0],  # nearly identical vector
        })
        cache = SemanticCache(embed_fn=embed_fn, similarity_threshold=0.9)
        cache.put("what is the refund policy", "30 days")
        result = cache.get("tell me about refunds")
        assert result == "30 days"

    def test_dissimilar_query_below_threshold_misses(self):
        embed_fn = make_embed_fn({
            "what is the refund policy": [1.0, 0.0, 0.0],
            "what's the weather today": [0.0, 1.0, 0.0],  # orthogonal
        })
        cache = SemanticCache(embed_fn=embed_fn, similarity_threshold=0.9)
        cache.put("what is the refund policy", "30 days")
        result = cache.get("what's the weather today")
        assert result is None

    def test_returns_best_matching_entry_among_multiple(self):
        embed_fn = make_embed_fn({
            "query a": [1.0, 0.0, 0.0],
            "query b": [0.0, 1.0, 0.0],
            "closest to a": [0.95, 0.05, 0.0],
        })
        cache = SemanticCache(embed_fn=embed_fn, similarity_threshold=0.5)
        cache.put("query a", "response A")
        cache.put("query b", "response B")
        result = cache.get("closest to a")
        assert result == "response A"

    def test_expired_entry_is_not_returned(self):
        embed_fn = make_embed_fn({"query": [1.0, 0.0]})
        cache = SemanticCache(embed_fn=embed_fn)
        cache.put("query", "response", ttl_seconds=0.01)
        time.sleep(0.05)
        result = cache.get("query")
        assert result is None

    def test_custom_ttl_on_put_overrides_default(self):
        embed_fn = make_embed_fn({"query": [1.0, 0.0]})
        cache = SemanticCache(embed_fn=embed_fn, default_ttl_seconds=3600)
        cache.put("query", "response", ttl_seconds=0.01)
        time.sleep(0.05)
        assert cache.get("query") is None

    def test_default_ttl_used_when_not_specified_on_put(self):
        embed_fn = make_embed_fn({"query": [1.0, 0.0]})
        cache = SemanticCache(embed_fn=embed_fn, default_ttl_seconds=3600)
        cache.put("query", "response")  # no ttl_seconds override
        # Should still be fresh immediately after put.
        assert cache.get("query") == "response"


class TestSemanticCacheStats:
    def test_stats_on_empty_cache(self):
        cache = SemanticCache(embed_fn=make_embed_fn({}))
        assert cache.stats() == {"active_entries": 0}

    def test_stats_counts_active_entries(self):
        embed_fn = make_embed_fn({"a": [1.0], "b": [0.0]})
        cache = SemanticCache(embed_fn=embed_fn)
        cache.put("a", "response a")
        cache.put("b", "response b")
        assert cache.stats() == {"active_entries": 2}

    def test_stats_excludes_expired_entries(self):
        embed_fn = make_embed_fn({"a": [1.0]})
        cache = SemanticCache(embed_fn=embed_fn)
        cache.put("a", "response a", ttl_seconds=0.01)
        time.sleep(0.05)
        assert cache.stats() == {"active_entries": 0}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])