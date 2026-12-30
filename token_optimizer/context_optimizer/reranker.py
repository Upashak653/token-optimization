"""
context_optimizer/reranker.py

Cross-encoder reranking for context pruning / relevance filtering.
Includes exact-match term recall and structural density boosting to prevent
cross-encoders (like BGE) from favoring verbose prose paraphrases over 
dense code, commands, or parameter configurations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from token_optimizer.core.config import DEFAULT_RERANKER_MODEL_NAME

DEFAULT_CROSS_ENCODER_MODEL = DEFAULT_RERANKER_MODEL_NAME


def calculate_factual_density(query: str, text: str) -> float:
    """
    Computes density with expanded structural signals (supporting single-quoted
    SQL commands and CLI statements) to prevent exact-word repetition bias.
    """
    query_tokens = set(re.findall(r"[\w\-\.\:\/]+", query.lower()))
    if not query_tokens:
        return 0.0

    text_tokens = set(re.findall(r"[\w\-\.\:\/]+", text.lower()))
    matched_tokens = query_tokens.intersection(text_tokens)
    token_recall = len(matched_tokens) / len(query_tokens)

    # Expanded code/command block detection (handles backticks, triple backticks, and single-quoted SQL/CLI)
    has_code_or_command = 1.0 if (
        "```" in text 
        or "`" in text 
        or "'" in text and ("SELECT" in text or "DISCARD" in text or "systemctl" in text)
    ) else 0.0

    number_matches = len(re.findall(r"\b\d+(\.\d+)?\b", text))
    number_density = min(1.0, number_matches * 0.2)

    structural_score = (has_code_or_command * 0.7) + (number_density * 0.3)

    # Shift balance to weight structural/command indicators higher than strict word recall
    return (0.4 * token_recall) + (0.6 * structural_score)

class CrossEncoderModel(Protocol):
    """
    Structural type matching sentence_transformers.CrossEncoder's
    .predict() signature -- lets tests inject a fake without importing the
    real library.
    """

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


@dataclass
class RerankedChunk:
    chunk_id: str
    text: str
    original_score: float
    rerank_score: float


class CrossEncoderReranker:
    """
    Wraps a CrossEncoder model (sentence-transformers or BGEReranker adapter)
    with hybrid factual density scoring.
    """

    def __init__(self, model_name: str = DEFAULT_CROSS_ENCODER_MODEL) -> None:
        self._model_name = model_name
        self._model: CrossEncoderModel | None = None

    def _load_model(self) -> CrossEncoderModel:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers not installed. Run: "
                    "pip install sentence-transformers --break-system-packages"
                ) from exc
            self._model = CrossEncoder(self._model_name)

        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, str, float]],
        *,
        top_k: int | None = None,
        density_weight: float = 0.35,
    ) -> list[RerankedChunk]:
        """
        Scores candidate chunks jointly with the query and applies exact-match
        term boosting to prevent paraphrase bias.
        """
        if not candidates:
            return []

        model = self._load_model()
        pairs = [(query, text) for _, text, _ in candidates]
        raw_scores = model.predict(pairs)

        reranked: list[RerankedChunk] = []

        for (cid, text, orig_score), raw_score in zip(candidates, raw_scores):
            # Compute exact term recall & structural density
            density = calculate_factual_density(query, text)

            # Hybrid score fusion: blends semantic cross-encoder logits with factual density
            combined_score = ((1.0 - density_weight) * float(raw_score)) + (
                density_weight * density
            )

            reranked.append(
                RerankedChunk(
                    chunk_id=cid,
                    text=text,
                    original_score=orig_score,
                    rerank_score=round(combined_score, 4),
                )
            )

        reranked.sort(key=lambda c: c.rerank_score, reverse=True)

        if top_k is not None:
            reranked = reranked[:top_k]

        return reranked


def inject_reranker(
    model: CrossEncoderModel, model_name: str = "injected"
) -> CrossEncoderReranker:
    """
    Test/dependency-injection helper for pre-supplied models.
    """
    reranker = CrossEncoderReranker(model_name=model_name)
    reranker._model = model
    return reranker