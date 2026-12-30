"""
Unit tests for token_optimizer.context_optimizer.reranker.

Uses inject_reranker with a fake CrossEncoderModel throughout -- no real
sentence-transformers download needed, matching the project's existing
pattern for testing model-backed components (fake Gemini responses, fake
embeddings elsewhere in the suite).
"""
import pytest

from token_optimizer.context_optimizer.reranker import (
    DEFAULT_CROSS_ENCODER_MODEL,
    CrossEncoderReranker,
    RerankedChunk,
    inject_reranker,
)


class FakeCrossEncoder:
    """Deterministic fake: returns a score based on a lookup dict keyed
    by candidate text, or 0.0 for anything not in the dict. Lets tests
    control exactly what "relevance" each pair gets without needing a
    real model."""

    def __init__(self, scores_by_text: dict[str, float] | None = None):
        self.scores_by_text = scores_by_text or {}
        self.received_pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.received_pairs = pairs
        return [self.scores_by_text.get(text, 0.0) for _, text in pairs]


# --- CrossEncoderReranker construction / lazy load ------------------------------

class TestCrossEncoderRerankerConstruction:
    def test_construction_does_not_load_model(self):
        # Lazy-load contract: building the object must not touch
        # sentence-transformers at all.
        reranker = CrossEncoderReranker()
        assert reranker._model is None

    def test_default_model_name_is_set(self):
        # Default was switched from the sentence-transformers reference
        # model to BAAI/bge-reranker-base (see core/config.py) after
        # evaluating both against real content in rag_pipeline_demo.py.
        # This test reads the constant rather than hardcoding the string,
        # so it can't silently drift out of sync with the real default.
        reranker = CrossEncoderReranker()
        assert reranker._model_name == DEFAULT_CROSS_ENCODER_MODEL

    def test_default_model_is_bge_reranker(self):
        # Explicit pin: confirms the actual current default is what we
        # intend it to be, not just "whatever the constant says" (which
        # would pass even if the constant itself were wrong).
        reranker = CrossEncoderReranker()
        assert reranker._model_name == "BAAI/bge-reranker-base"

    def test_custom_model_name_is_respected(self):
        reranker = CrossEncoderReranker(model_name="custom/model-name")
        assert reranker._model_name == "custom/model-name"

    def test_load_model_raises_helpful_error_without_sentence_transformers(self):
        # We can't easily simulate an ImportError for an installed
        # package without monkeypatching sys.modules, so this test only
        # runs meaningfully in environments where sentence-transformers
        # is absent. Skip gracefully otherwise.
        try:
            import sentence_transformers  # noqa: F401
            pytest.skip("sentence-transformers is installed; ImportError path not reachable")
        except ImportError:
            reranker = CrossEncoderReranker()
            with pytest.raises(ImportError, match="sentence-transformers not installed"):
                reranker._load_model()


# --- inject_reranker ------------------------------------------------------------

class TestInjectReranker:
    def test_returns_cross_encoder_reranker_instance(self):
        fake = FakeCrossEncoder()
        reranker = inject_reranker(fake)
        assert isinstance(reranker, CrossEncoderReranker)

    def test_injected_model_is_used_without_loading(self):
        fake = FakeCrossEncoder()
        reranker = inject_reranker(fake)
        assert reranker._model is fake

    def test_default_injected_model_name(self):
        fake = FakeCrossEncoder()
        reranker = inject_reranker(fake)
        assert reranker._model_name == "injected"

    def test_custom_model_name_via_injection(self):
        fake = FakeCrossEncoder()
        reranker = inject_reranker(fake, model_name="test-model")
        assert reranker._model_name == "test-model"


# --- CrossEncoderReranker.rerank -------------------------------------------------

class TestRerank:
    def test_empty_candidates_returns_empty_list(self):
        reranker = inject_reranker(FakeCrossEncoder())
        result = reranker.rerank("query", [])
        assert result == []

    def test_empty_candidates_does_not_call_model(self):
        fake = FakeCrossEncoder()
        reranker = inject_reranker(fake)
        reranker.rerank("query", [])
        assert fake.received_pairs == []

    def test_reranks_by_score_descending(self):
        fake = FakeCrossEncoder(
            scores_by_text={"low relevance": 0.2, "high relevance": 0.9, "mid relevance": 0.5}
        )
        reranker = inject_reranker(fake)
        candidates = [
            ("c1", "low relevance", 0.8),   # original score misleadingly high
            ("c2", "high relevance", 0.3),  # original score misleadingly low
            ("c3", "mid relevance", 0.5),
        ]
        result = reranker.rerank("query", candidates)
        assert [r.chunk_id for r in result] == ["c2", "c3", "c1"]

    def test_rerank_score_reflects_model_output_not_original_score(self):
    # Updated for the density-blending feature: rerank_score is now
    # (1 - density_weight) * raw_model_score + density_weight * density,
    # not a raw passthrough. "query" and "text a" share no tokens, so
    # density=0.0 here, making this an easy case to verify by hand:
    # 0.65 * 0.95 + 0.35 * 0.0 = 0.6175.
        fake = FakeCrossEncoder(scores_by_text={"text a": 0.95})
        reranker = inject_reranker(fake)
        result = reranker.rerank("query", [("c1", "text a", 0.1)])
        assert result[0].rerank_score == pytest.approx(0.6175)
        assert result[0].original_score == 0.1

    def test_query_paired_correctly_with_each_candidate(self):
        fake = FakeCrossEncoder()
        reranker = inject_reranker(fake)
        candidates = [("c1", "text a", 0.5), ("c2", "text b", 0.5)]
        reranker.rerank("my query", candidates)
        assert fake.received_pairs == [("my query", "text a"), ("my query", "text b")]

    def test_top_k_truncates_result(self):
        fake = FakeCrossEncoder(
            scores_by_text={"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}
        )
        reranker = inject_reranker(fake)
        candidates = [("c1", "a", 0), ("c2", "b", 0), ("c3", "c", 0), ("c4", "d", 0)]
        result = reranker.rerank("q", candidates, top_k=2)
        assert len(result) == 2
        assert [r.chunk_id for r in result] == ["c1", "c2"]

    def test_top_k_none_returns_all_candidates(self):
        fake = FakeCrossEncoder(scores_by_text={"a": 0.9, "b": 0.8})
        reranker = inject_reranker(fake)
        candidates = [("c1", "a", 0), ("c2", "b", 0)]
        result = reranker.rerank("q", candidates, top_k=None)
        assert len(result) == 2

    def test_top_k_larger_than_candidate_count_returns_all(self):
        fake = FakeCrossEncoder(scores_by_text={"a": 0.9})
        reranker = inject_reranker(fake)
        result = reranker.rerank("q", [("c1", "a", 0)], top_k=10)
        assert len(result) == 1

    def test_returns_list_of_reranked_chunk(self):
        fake = FakeCrossEncoder(scores_by_text={"a": 0.5})
        reranker = inject_reranker(fake)
        result = reranker.rerank("q", [("c1", "a", 0.3)])
        assert isinstance(result[0], RerankedChunk)

    def test_rerank_score_is_float_even_if_model_returns_numpy_like(self):
        # Guards the float(score) cast -- a model returning e.g. a numpy
        # float32 should still come back as a plain Python float.
        class NumpyLikeScore:
            def __float__(self):
                return 0.77

        class WeirdScoreModel:
            def predict(self, pairs):
                return [NumpyLikeScore() for _ in pairs]

        reranker = inject_reranker(WeirdScoreModel())
        result = reranker.rerank("q", [("c1", "text", 0.1)])
        assert isinstance(result[0].rerank_score, float)
    # 0.65 * 0.77 + 0.35 * 0.0 = 0.5005 (density=0, no shared tokens)
        assert result[0].rerank_score == pytest.approx(0.5005)

    def test_single_candidate_returns_single_result(self):
        fake = FakeCrossEncoder(scores_by_text={"only": 0.5})
        reranker = inject_reranker(fake)
        result = reranker.rerank("q", [("c1", "only", 0.2)])
        assert len(result) == 1
        assert result[0].chunk_id == "c1"

    def test_ties_in_rerank_score_do_not_raise(self):
        fake = FakeCrossEncoder(scores_by_text={"a": 0.5, "b": 0.5})
        reranker = inject_reranker(fake)
        result = reranker.rerank("q", [("c1", "a", 0), ("c2", "b", 0)])
        assert len(result) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])