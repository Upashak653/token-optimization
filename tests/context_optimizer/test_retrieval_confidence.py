"""
Unit tests for token_optimizer.context_optimizer.retrieval_confidence.
"""
import pytest

from token_optimizer.context_optimizer.retrieval_confidence import (
    RetrievalConfidence,
    assess_retrieval_confidence,
)


def make_embed_fn(vectors: dict[str, list[float]]):
    default = [0.0, 0.0, 1.0]

    def embed_fn(text: str) -> list[float]:
        return vectors.get(text, default)

    return embed_fn


class TestAssessRetrievalConfidenceEdgeCases:
    def test_empty_list_is_trivially_confident(self):
        result = assess_retrieval_confidence([], embed_fn=make_embed_fn({}))
        assert result.is_confident is True
        assert result.mean_similarity_to_centroid == 1.0

    def test_single_chunk_is_trivially_confident(self):
        result = assess_retrieval_confidence(
            [("c1", "some text")], embed_fn=make_embed_fn({})
        )
        assert result.is_confident is True
        assert "nothing to compare" in result.reason

    def test_does_not_call_embed_fn_for_fewer_than_two_chunks(self):
        calls = []

        def tracking(text):
            calls.append(text)
            return [1.0, 0.0]

        assess_retrieval_confidence([("c1", "text")], embed_fn=tracking)
        assert calls == []


class TestAssessRetrievalConfidenceCoherentBatch:
    def test_identical_chunks_are_maximally_confident(self):
        vectors = {"a": [1.0, 0.0], "b": [1.0, 0.0]}
        result = assess_retrieval_confidence(
            [("c1", "a"), ("c2", "b")], embed_fn=make_embed_fn(vectors)
        )
        assert result.mean_similarity_to_centroid == pytest.approx(1.0)
        assert result.is_confident is True

    def test_near_identical_chunks_pass_default_threshold(self):
        vectors = {
            "refund policy statement": [1.0, 0.0, 0.0],
            "refunds processed 30 days": [0.95, 0.05, 0.0],
            "our refund window is 30 days": [0.92, 0.08, 0.0],
        }
        chunks = [
            ("c1", "refund policy statement"),
            ("c2", "refunds processed 30 days"),
            ("c3", "our refund window is 30 days"),
        ]
        result = assess_retrieval_confidence(chunks, embed_fn=make_embed_fn(vectors))
        assert result.is_confident is True

    def test_reason_mentions_coherent_for_confident_result(self):
        vectors = {"a": [1.0, 0.0], "b": [1.0, 0.0]}
        result = assess_retrieval_confidence(
            [("c1", "a"), ("c2", "b")], embed_fn=make_embed_fn(vectors)
        )
        assert "coherent" in result.reason


class TestAssessRetrievalConfidenceScatteredBatch:
    def test_orthogonal_chunks_fail_default_threshold(self):
        vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
        result = assess_retrieval_confidence(
            [("c1", "a"), ("c2", "b")], embed_fn=make_embed_fn(vectors)
        )
        assert result.is_confident is False

    def test_reason_mentions_scattered_and_multi_facet_caveat(self):
        vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
        result = assess_retrieval_confidence(
            [("c1", "a"), ("c2", "b")], embed_fn=make_embed_fn(vectors)
        )
        assert "scattered" in result.reason
        assert "multi-facet" in result.reason

    def test_mostly_relevant_with_one_outlier_lowers_confidence(self):
        vectors = {
            "a": [1.0, 0.0, 0.0],
            "b": [0.95, 0.05, 0.0],
            "outlier": [0.0, 1.0, 0.0],
        }
        chunks = [("c1", "a"), ("c2", "b"), ("c3", "outlier")]
        result = assess_retrieval_confidence(chunks, embed_fn=make_embed_fn(vectors))
        # Two agree, one is an outlier -> mean centroid similarity should
        # be meaningfully below the two-chunk-only case.
        pair_only = assess_retrieval_confidence(chunks[:2], embed_fn=make_embed_fn(vectors))
        assert result.mean_similarity_to_centroid < pair_only.mean_similarity_to_centroid


class TestAssessRetrievalConfidenceThreshold:
    def test_custom_threshold_is_respected(self):
        vectors = {"a": [1.0, 0.0], "b": [0.7, 0.3]}
        strict = assess_retrieval_confidence(
            [("c1", "a"), ("c2", "b")], embed_fn=make_embed_fn(vectors), confidence_threshold=0.999
        )
        loose = assess_retrieval_confidence(
            [("c1", "a"), ("c2", "b")], embed_fn=make_embed_fn(vectors), confidence_threshold=0.1
        )
        assert strict.is_confident is False
        assert loose.is_confident is True

    def test_returns_retrieval_confidence_instance(self):
        result = assess_retrieval_confidence(
            [("c1", "a"), ("c2", "b")], embed_fn=make_embed_fn({})
        )
        assert isinstance(result, RetrievalConfidence)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])