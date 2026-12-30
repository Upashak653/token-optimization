"""
Unit tests for token_optimizer.context_optimizer.compression_fidelity.
"""
import pytest

from token_optimizer.context_optimizer.compression_fidelity import (
    FidelityResult,
    score_compression_fidelity,
)


def make_embed_fn(vectors: dict[str, list[float]]):
    default = [0.0, 0.0, 1.0]

    def embed_fn(text: str) -> list[float]:
        return vectors.get(text, default)

    return embed_fn


class TestScoreCompressionFidelityEdgeCases:
    def test_empty_compressed_text_scores_zero(self):
        result = score_compression_fidelity(
            "Some original text.", "", embed_fn=make_embed_fn({})
        )
        assert result.similarity_score == 0.0
        assert result.is_high_fidelity is False
        assert "empty" in result.reason

    def test_whitespace_only_compressed_text_scores_zero(self):
        result = score_compression_fidelity(
            "Some original text.", "   ", embed_fn=make_embed_fn({})
        )
        assert result.similarity_score == 0.0

    def test_empty_original_text_is_trivially_high_fidelity(self):
        result = score_compression_fidelity("", "some compressed text", embed_fn=make_embed_fn({}))
        assert result.similarity_score == 1.0
        assert result.is_high_fidelity is True

    def test_does_not_call_embed_fn_for_empty_compressed_text(self):
        calls = []

        def tracking(text):
            calls.append(text)
            return [1.0, 0.0]

        score_compression_fidelity("original", "", embed_fn=tracking)
        assert calls == []


class TestScoreCompressionFidelityGoodCompression:
    def test_near_identical_meaning_scores_high(self):
        vectors = {
            "full original sentence with details": [1.0, 0.1, 0.0],
            "shorter version": [0.98, 0.05, 0.0],
        }
        result = score_compression_fidelity(
            "full original sentence with details",
            "shorter version",
            embed_fn=make_embed_fn(vectors),
        )
        assert result.is_high_fidelity is True

    def test_identical_text_scores_maximum_similarity(self):
        vectors = {"same text": [1.0, 0.0]}
        result = score_compression_fidelity(
            "same text", "same text", embed_fn=make_embed_fn(vectors)
        )
        assert result.similarity_score == pytest.approx(1.0)

    def test_reason_mentions_preserves_meaning_for_high_fidelity(self):
        vectors = {"a": [1.0, 0.0], "b": [0.99, 0.01]}
        result = score_compression_fidelity("a", "b", embed_fn=make_embed_fn(vectors))
        assert "preserves meaning" in result.reason


class TestScoreCompressionFidelityBadCompression:
    def test_unrelated_compressed_text_scores_low(self):
        vectors = {
            "payment dispute details": [1.0, 0.0],
            "completely unrelated topic": [0.0, 1.0],
        }
        result = score_compression_fidelity(
            "payment dispute details",
            "completely unrelated topic",
            embed_fn=make_embed_fn(vectors),
        )
        assert result.is_high_fidelity is False

    def test_reason_mentions_lost_meaning_and_disclaimer_for_low_fidelity(self):
        vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0]}
        result = score_compression_fidelity("a", "b", embed_fn=make_embed_fn(vectors))
        assert "lost significant meaning" in result.reason
        assert "factual-accuracy" in result.reason


class TestScoreCompressionFidelityThreshold:
    def test_custom_threshold_is_respected(self):
        vectors = {"a": [1.0, 0.0], "b": [0.8, 0.6]}
        strict = score_compression_fidelity(
            "a", "b", embed_fn=make_embed_fn(vectors), fidelity_threshold=0.95
        )
        loose = score_compression_fidelity(
            "a", "b", embed_fn=make_embed_fn(vectors), fidelity_threshold=0.5
        )
        assert strict.is_high_fidelity is False
        assert loose.is_high_fidelity is True

    def test_returns_fidelity_result_instance(self):
        result = score_compression_fidelity(
            "a", "b", embed_fn=make_embed_fn({"a": [1.0], "b": [1.0]})
        )
        assert isinstance(result, FidelityResult)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])