"""
Unit tests for token_optimizer.router.persistent_semantic_cache.

Each test gets a fresh temp SQLite file (pytest's tmp_path). Several
tests explicitly simulate a "restart" by constructing a brand-new
PersistentSemanticCache instance pointed at the same db file -- this is
the actual property this module exists to prove, so it's tested
directly, not just assumed.
"""
import time

import pytest

from token_optimizer.router.persistent_semantic_cache import PersistentSemanticCache


def make_embed_fn(vectors: dict[str, list[float]]):
    default = [0.0, 0.0, 1.0]

    def embed_fn(text: str) -> list[float]:
        return vectors.get(text, default)

    return embed_fn


class TestPersistentSemanticCacheBasics:
    def test_get_on_empty_cache_returns_none(self, tmp_path):
        cache = PersistentSemanticCache(embed_fn=make_embed_fn({}), db_path=tmp_path / "c.db")
        assert cache.get("anything") is None

    def test_put_then_get_identical_query_hits(self, tmp_path):
        embed_fn = make_embed_fn({"refund policy": [1.0, 0.0, 0.0]})
        cache = PersistentSemanticCache(embed_fn=embed_fn, db_path=tmp_path / "c.db")
        cache.put("refund policy", "30 days")
        assert cache.get("refund policy") == "30 days"

    def test_similar_query_above_threshold_hits(self, tmp_path):
        embed_fn = make_embed_fn({
            "refund policy": [1.0, 0.0, 0.0],
            "tell me about refunds": [0.99, 0.01, 0.0],
        })
        cache = PersistentSemanticCache(embed_fn=embed_fn, similarity_threshold=0.9, db_path=tmp_path / "c.db")
        cache.put("refund policy", "30 days")
        assert cache.get("tell me about refunds") == "30 days"

    def test_dissimilar_query_below_threshold_misses(self, tmp_path):
        embed_fn = make_embed_fn({
            "refund policy": [1.0, 0.0, 0.0],
            "weather report": [0.0, 1.0, 0.0],
        })
        cache = PersistentSemanticCache(embed_fn=embed_fn, similarity_threshold=0.9, db_path=tmp_path / "c.db")
        cache.put("refund policy", "30 days")
        assert cache.get("weather report") is None

    def test_stats_counts_entries(self, tmp_path):
        embed_fn = make_embed_fn({"a": [1.0], "b": [0.0]})
        cache = PersistentSemanticCache(embed_fn=embed_fn, db_path=tmp_path / "c.db")
        cache.put("a", "response a")
        cache.put("b", "response b")
        assert cache.stats() == {"active_entries": 2}


class TestPersistentSemanticCacheSurvivesRestart:
    """The core property this module exists for: an entry written by one
    instance is readable by a completely different instance pointed at
    the same db file -- simulating a process restart."""

    def test_entry_survives_new_instance_same_db_path(self, tmp_path):
        db_path = tmp_path / "shared.db"
        embed_fn = make_embed_fn({"refund policy": [1.0, 0.0]})

        cache_before_restart = PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path)
        cache_before_restart.put("refund policy", "Refunds within 30 days.")

        # Simulate restart: brand new object, no shared Python state,
        # only the db file connects them.
        cache_after_restart = PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path)
        result = cache_after_restart.get("refund policy")

        assert result == "Refunds within 30 days."

    def test_stats_survive_restart(self, tmp_path):
        db_path = tmp_path / "shared.db"
        embed_fn = make_embed_fn({"a": [1.0], "b": [0.0]})

        cache1 = PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path)
        cache1.put("a", "response a")
        cache1.put("b", "response b")

        cache2 = PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path)
        assert cache2.stats() == {"active_entries": 2}

    def test_multiple_restarts_accumulate_correctly(self, tmp_path):
        db_path = tmp_path / "shared.db"
        embed_fn = make_embed_fn({"x": [1.0], "y": [0.0], "z": [0.5]})

        PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path).put("x", "rx")
        PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path).put("y", "ry")
        final = PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path)
        final.put("z", "rz")

        assert final.stats() == {"active_entries": 3}


class TestPersistentSemanticCacheTTL:
    def test_expired_entry_is_not_returned(self, tmp_path):
        embed_fn = make_embed_fn({"query": [1.0, 0.0]})
        cache = PersistentSemanticCache(embed_fn=embed_fn, db_path=tmp_path / "c.db")
        cache.put("query", "response", ttl_seconds=0.01)
        time.sleep(0.05)
        assert cache.get("query") is None

    def test_expired_entries_excluded_from_stats(self, tmp_path):
        embed_fn = make_embed_fn({"query": [1.0, 0.0]})
        cache = PersistentSemanticCache(embed_fn=embed_fn, db_path=tmp_path / "c.db")
        cache.put("query", "response", ttl_seconds=0.01)
        time.sleep(0.05)
        assert cache.stats() == {"active_entries": 0}

    def test_default_ttl_used_when_not_specified(self, tmp_path):
        embed_fn = make_embed_fn({"query": [1.0, 0.0]})
        cache = PersistentSemanticCache(
            embed_fn=embed_fn, db_path=tmp_path / "c.db", default_ttl_seconds=3600
        )
        cache.put("query", "response")
        assert cache.get("query") == "response"

    def test_ttl_persists_correctly_across_restart(self, tmp_path):
        db_path = tmp_path / "shared.db"
        embed_fn = make_embed_fn({"query": [1.0, 0.0]})

        cache1 = PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path)
        cache1.put("query", "response", ttl_seconds=0.01)
        time.sleep(0.05)

        cache2 = PersistentSemanticCache(embed_fn=embed_fn, db_path=db_path)
        # TTL info was stored in the db, not in Python memory -- the new
        # instance should still correctly treat this as expired.
        assert cache2.get("query") is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])