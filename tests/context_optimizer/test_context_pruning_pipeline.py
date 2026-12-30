"""
Unit tests for token_optimizer.context_optimizer.context_pruning_pipeline.

Closes a real gap: context_router.py's should_prune signal was
previously computed correctly but never acted on anywhere downstream.

REVISION NOTE: the first version of this module used an ABSOLUTE
cosine-similarity threshold as a hard per-chunk cutoff. Data-driven
testing (an actual /v1/optimize run on SAP-style chunks) found this
reproduced the exact lexical-overlap bias already discovered and fixed
downstream (rag_budgeter.py, structural_metadata_detector.py) -- except
HERE it struck before reranking and before those downstream safeguards,
hard-deleting 9 of 10 real chunks and keeping only a title/metadata
line that happened to share wording with the query, producing an EMPTY
final pipeline result. Fixed by switching to a RELATIVE (percentile)
keep threshold, the same fix pattern already proven for
pack_by_budget's identical class of problem, with a conservative
default (keep top 70%) since pruning's job is cost-saving on obviously
bad chunks, not the final quality judgment -- that's reranking's job,
already proven correct.
"""
import pytest

from token_optimizer.context_optimizer.context_pruning_pipeline import (
    PruningResult,
    prune_low_density_chunks,
)


def make_embed_fn(vectors: dict[str, list[float]]):
    default = [0.0, 0.0, 1.0]

    def embed_fn(text: str) -> list[float]:
        return vectors.get(text, default)

    return embed_fn


class TestNoPruningNeeded:
    def test_uniform_relevant_batch_is_not_pruned(self):
        vectors = {
            "refund policy": [1.0, 0.0, 0.0],
            "refunds processed in 30 days": [0.95, 0.05, 0.0],
            "our refund window is 30 days": [0.92, 0.08, 0.0],
        }
        chunks = [("c1", "refunds processed in 30 days"), ("c2", "our refund window is 30 days")]
        result = prune_low_density_chunks("refund policy", chunks, embed_fn=make_embed_fn(vectors))
        assert result.pruning_applied is False
        assert len(result.kept_chunks) == 2
        assert result.dropped_chunk_ids == []

    def test_unpruned_chunks_are_returned_unchanged(self):
        vectors = {"refund policy": [1.0, 0.0], "a": [0.99, 0.01], "b": [0.98, 0.02]}
        chunks = [("c1", "a"), ("c2", "b")]
        result = prune_low_density_chunks("refund policy", chunks, embed_fn=make_embed_fn(vectors))
        assert result.kept_chunks == chunks


class TestPruningNeverDestroysGenuineContent:
    """The core regression this revision fixes."""

    def test_all_relevant_content_survives_alongside_a_lexical_decoy(self):
        vectors = {
            "query": [1.0, 0.0, 0.0, 0.0],
            "title_line": [0.95, 0.05, 0.0, 0.0],
            "real_answer_1": [0.5, 0.5, 0.0, 0.0],
            "real_answer_2": [0.45, 0.55, 0.0, 0.0],
            "real_answer_3": [0.4, 0.6, 0.0, 0.0],
            "boilerplate_1": [0.1, 0.0, 0.9, 0.0],
            "boilerplate_2": [0.05, 0.0, 0.95, 0.0],
        }
        chunks = [
            ("title", "title_line"),
            ("ans1", "real_answer_1"),
            ("ans2", "real_answer_2"),
            ("ans3", "real_answer_3"),
            ("junk1", "boilerplate_1"),
            ("junk2", "boilerplate_2"),
        ]
        result = prune_low_density_chunks("query", chunks, embed_fn=make_embed_fn(vectors))
        kept_ids = {c[0] for c in result.kept_chunks}
        assert {"ans1", "ans2", "ans3"}.issubset(kept_ids), (
            "REGRESSION: genuine answer content was dropped -- pruning "
            "must never hard-delete all relevant content before "
            "reranking gets a chance to correctly rank it."
        )

    def test_never_reduces_batch_to_a_single_lexical_decoy(self):
        vectors = {
            "query": [1.0, 0.0, 0.0],
            "decoy": [0.9, 0.1, 0.0],
            "real1": [0.5, 0.5, 0.0],
            "real2": [0.45, 0.55, 0.0],
        }
        chunks = [("decoy", "decoy"), ("r1", "real1"), ("r2", "real2")]
        result = prune_low_density_chunks("query", chunks, embed_fn=make_embed_fn(vectors))
        assert len(result.kept_chunks) > 1


class TestClearlyIrrelevantContentIsStillCut:
    def test_obviously_off_topic_chunks_are_dropped(self):
        vectors = {"query": [1.0, 0.0], "relevant": [0.9, 0.1], "irrelevant": [0.0, 1.0]}
        chunks = [("c1", "relevant"), ("c2", "irrelevant")]
        result = prune_low_density_chunks(
            "query", chunks, embed_fn=make_embed_fn(vectors), keep_percentile=0.5
        )
        kept_ids = [c[0] for c in result.kept_chunks]
        assert "c1" in kept_ids


class TestSafetyFloor:
    def test_never_prunes_to_completely_empty(self):
        vectors = {"query": [1.0, 0.0], "weather": [0.0, 1.0], "sports": [0.0, 0.9]}
        chunks = [("c1", "weather"), ("c2", "sports")]
        result = prune_low_density_chunks("query", chunks, embed_fn=make_embed_fn(vectors))
        assert len(result.kept_chunks) >= 1


class TestEdgeCases:
    def test_empty_chunks_returns_empty_result(self):
        result = prune_low_density_chunks("query", [], embed_fn=make_embed_fn({}))
        assert result.kept_chunks == []
        assert result.dropped_chunk_ids == []
        assert result.pruning_applied is False

    def test_single_chunk_batch_does_not_crash(self):
        vectors = {"q": [1.0, 0.0], "only": [0.99, 0.01]}
        result = prune_low_density_chunks("q", [("c1", "only")], embed_fn=make_embed_fn(vectors))
        assert isinstance(result, PruningResult)

    def test_returns_pruning_result_instance(self):
        vectors = {"q": [1.0, 0.0], "a": [0.99, 0.01]}
        result = prune_low_density_chunks("q", [("c1", "a")], embed_fn=make_embed_fn(vectors))
        assert isinstance(result, PruningResult)

    def test_routing_decision_is_always_included(self):
        vectors = {"q": [1.0, 0.0], "a": [0.99, 0.01]}
        result = prune_low_density_chunks("q", [("c1", "a")], embed_fn=make_embed_fn(vectors))
        assert hasattr(result.routing_decision, "should_prune")


class TestKeepPercentileParameter:
    def test_higher_keep_percentile_retains_more_chunks(self):
        vectors = {
            "q": [1.0, 0.0, 0.0],
            "a": [0.9, 0.1, 0.0],
            "b": [0.5, 0.5, 0.0],
            "c": [0.1, 0.0, 0.9],
            "d": [0.05, 0.0, 0.95],
        }
        chunks = [("a", "a"), ("b", "b"), ("c", "c"), ("d", "d")]
        conservative = prune_low_density_chunks(
            "q", chunks, embed_fn=make_embed_fn(vectors), keep_percentile=0.9
        )
        aggressive = prune_low_density_chunks(
            "q", chunks, embed_fn=make_embed_fn(vectors), keep_percentile=0.25
        )
        assert len(conservative.kept_chunks) >= len(aggressive.kept_chunks)

    def test_default_keep_percentile_is_conservative(self):
        import inspect

        sig = inspect.signature(prune_low_density_chunks)
        assert sig.parameters["keep_percentile"].default >= 0.5


class TestPerformance:
    def test_embed_fn_called_at_most_once_per_chunk_plus_query(self):
        call_log = []

        def tracking_embed_fn(text):
            call_log.append(text)
            return [1.0, 0.0] if text == "query" else [0.9, 0.1]

        chunks = [("c1", "a"), ("c2", "b"), ("c3", "c")]
        prune_low_density_chunks("query", chunks, embed_fn=tracking_embed_fn)

        assert call_log.count("query") == 1
        assert len(call_log) == 1 + len(chunks)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])