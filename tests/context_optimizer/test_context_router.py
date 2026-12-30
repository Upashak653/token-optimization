"""
Unit tests for token_optimizer.context_optimizer.context_router.

Uses hand-picked fake embeddings (same fake-embed_fn pattern as
test_semantic_cache.py) for fully deterministic similarity control.
"""
import pytest

from token_optimizer.context_optimizer.context_router import (
    ContextRouter,
    ContextRoutingDecision,
)


def make_embed_fn(vectors: dict[str, list[float]]):
    default = [0.0, 0.0, 1.0]

    def embed_fn(text: str) -> list[float]:
        return vectors.get(text, default)

    return embed_fn


class TestContextRouterEmptyInput:
    def test_empty_chunks_returns_no_prune_needed(self):
        router = ContextRouter(embed_fn=make_embed_fn({}))
        result = router.route("query", [])
        assert result.should_prune is False
        assert result.mean_relevance == 0.0
        assert result.relevance_spread == 0.0

    def test_empty_chunks_does_not_call_embed_fn_on_query(self):
        # Since there's nothing to compare against, embedding the query
        # itself would be wasted work — confirm it's skipped.
        calls = []

        def tracking_embed_fn(text):
            calls.append(text)
            return [1.0, 0.0]

        router = ContextRouter(embed_fn=tracking_embed_fn)
        router.route("query", [])
        assert calls == []


class TestContextRouterDenseBatch:
    def test_uniformly_relevant_batch_does_not_need_pruning(self):
        vectors = {
            "refund policy": [1.0, 0.0, 0.0],
            "refunds processed in 30 days": [0.95, 0.05, 0.0],
            "our refund window is 30 days": [0.92, 0.08, 0.0],
        }
        router = ContextRouter(embed_fn=make_embed_fn(vectors))
        chunks = [
            ("c1", "refunds processed in 30 days"),
            ("c2", "our refund window is 30 days"),
        ]
        result = router.route("refund policy", chunks)
        assert result.should_prune is False

    def test_dense_batch_has_high_mean_relevance(self):
        vectors = {
            "query": [1.0, 0.0],
            "chunk a": [1.0, 0.0],
            "chunk b": [0.99, 0.01],
        }
        router = ContextRouter(embed_fn=make_embed_fn(vectors))
        result = router.route("query", [("c1", "chunk a"), ("c2", "chunk b")])
        assert result.mean_relevance > 0.9

    def test_dense_batch_has_low_spread(self):
        vectors = {
            "query": [1.0, 0.0],
            "chunk a": [1.0, 0.0],
            "chunk b": [0.99, 0.01],
        }
        router = ContextRouter(embed_fn=make_embed_fn(vectors))
        result = router.route("query", [("c1", "chunk a"), ("c2", "chunk b")])
        assert result.relevance_spread < 0.1


class TestContextRouterMixedBatch:
    def test_off_topic_chunk_mixed_with_relevant_triggers_prune(self):
        vectors = {
            "refund policy": [1.0, 0.0, 0.0],
            "refunds processed in 30 days": [0.95, 0.05, 0.0],
            "the weather today is sunny": [0.0, 1.0, 0.0],
        }
        router = ContextRouter(embed_fn=make_embed_fn(vectors))
        chunks = [
            ("c1", "refunds processed in 30 days"),
            ("c2", "the weather today is sunny"),
        ]
        result = router.route("refund policy", chunks)
        assert result.should_prune is True

    def test_all_irrelevant_chunks_trigger_prune(self):
        vectors = {
            "refund policy": [1.0, 0.0],
            "weather report": [0.0, 1.0],
            "sports scores": [0.0, 1.0],
        }
        router = ContextRouter(embed_fn=make_embed_fn(vectors))
        chunks = [("c1", "weather report"), ("c2", "sports scores")]
        result = router.route("refund policy", chunks)
        assert result.should_prune is True

    def test_reason_mentions_wide_spread_when_applicable(self):
        vectors = {
            "q": [1.0, 0.0],
            "close": [0.99, 0.01],
            "far": [0.0, 1.0],
        }
        router = ContextRouter(embed_fn=make_embed_fn(vectors), density_threshold=0.0)
        result = router.route("q", [("c1", "close"), ("c2", "far")])
        assert "spread" in result.reason


class TestContextRouterThresholds:
    def test_custom_density_threshold_is_respected(self):
        # Verified: cosine_similarity([1,0], [0.5, 0.87]) ≈ 0.5
        vectors = {"q": [1.0, 0.0], "chunk": [0.5, 0.87]}
        router_strict = ContextRouter(embed_fn=make_embed_fn(vectors), density_threshold=0.9)
        router_loose = ContextRouter(embed_fn=make_embed_fn(vectors), density_threshold=0.3)

        strict_result = router_strict.route("q", [("c1", "chunk")])
        loose_result = router_loose.route("q", [("c1", "chunk")])

        assert strict_result.should_prune is True
        assert loose_result.should_prune is False

    def test_custom_spread_threshold_is_respected(self):
        vectors = {"q": [1.0, 0.0], "a": [1.0, 0.0], "b": [0.5, 0.5]}
        router_strict = ContextRouter(embed_fn=make_embed_fn(vectors), spread_threshold=0.1)
        router_loose = ContextRouter(embed_fn=make_embed_fn(vectors), spread_threshold=0.9)

        chunks = [("c1", "a"), ("c2", "b")]
        strict_result = router_strict.route("q", chunks)
        loose_result = router_loose.route("q", chunks)

        assert strict_result.should_prune is True
        assert loose_result.should_prune is False

    def test_single_chunk_has_zero_spread(self):
        vectors = {"q": [1.0, 0.0], "only chunk": [0.8, 0.2]}
        router = ContextRouter(embed_fn=make_embed_fn(vectors))
        result = router.route("q", [("c1", "only chunk")])
        assert result.relevance_spread == 0.0


class TestContextRouterReturnType:
    def test_returns_context_routing_decision_instance(self):
        router = ContextRouter(embed_fn=make_embed_fn({}))
        result = router.route("q", [("c1", "text")])
        assert isinstance(result, ContextRoutingDecision)

    def test_reason_is_non_empty_string(self):
        router = ContextRouter(embed_fn=make_embed_fn({}))
        result = router.route("q", [("c1", "text")])
        assert isinstance(result.reason, str)
        assert len(result.reason) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])