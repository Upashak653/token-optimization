"""
context_optimizer/context_router.py

Pre-flight gate that runs BEFORE reranker.py / rag_budgeter.py in the
pipeline: given a query and a batch of retrieved chunks, decide whether
the batch is semantically dense enough (on-topic) to send through as-is,
or whether it should be routed through pruning (reranker + budgeter)
first because it's a mixed bag of relevant and irrelevant material.

This module does NOT rerank, budget, or drop any chunks itself — it only
answers "is this batch worth pruning before it goes further", using mean
cosine similarity between the query and every chunk's embedding as a
cheap density signal. Actual pruning still happens in the existing
reranker.py -> rag_budgeter.py chain; this is a gate, not a new
compression stage.

Reuses the EmbedFn type from router/semantic_cache.py so both modules
can share one embedding function instance at the call site rather than
each owning their own embedding contract.
"""

from __future__ import annotations

from dataclasses import dataclass

from token_optimizer.router.semantic_cache import EmbedFn, cosine_similarity


@dataclass
class ContextRoutingDecision:
    should_prune: bool
    mean_relevance: float
    relevance_spread: float  # max - min similarity across chunks; high spread = mixed batch
    reason: str


class ContextRouter:
    """
    Cheap pre-flight check: average query-to-chunk similarity across a
    retrieved batch. Below density_threshold (or a wide spread between
    the most and least relevant chunk) signals a mixed-relevance batch
    that's worth pruning before reranking/budgeting spend more effort on
    it. Above threshold with a tight spread means the batch is uniformly
    on-topic — skip the extra pruning step and send as-is.
    """

    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        density_threshold: float = 0.6,
        spread_threshold: float = 0.35,
    ) -> None:
        self._embed_fn = embed_fn
        self._density_threshold = density_threshold
        self._spread_threshold = spread_threshold

    def route(
        self, query: str, chunks: list[tuple[str, str]]
    ) -> ContextRoutingDecision:
        """
        chunks: list of (chunk_id, text) tuples, as retrieved (any order).

        Empty chunk list is treated as trivially "no need to prune" —
        there's nothing to prune, so should_prune is False rather than
        raising or defaulting to True.
        """
        if not chunks:
            return ContextRoutingDecision(
                should_prune=False,
                mean_relevance=0.0,
                relevance_spread=0.0,
                reason="no chunks provided",
            )

        query_embedding = self._embed_fn(query)
        similarities = [
            cosine_similarity(query_embedding, self._embed_fn(text))
            for _, text in chunks
        ]

        mean_relevance = sum(similarities) / len(similarities)
        spread = max(similarities) - min(similarities)

        low_density = mean_relevance < self._density_threshold
        wide_spread = spread > self._spread_threshold

        should_prune = low_density or wide_spread

        if low_density and wide_spread:
            reason = (
                f"low mean relevance ({mean_relevance:.2f}) and wide spread "
                f"({spread:.2f}) — mixed batch, prune before reranking"
            )
        elif low_density:
            reason = f"low mean relevance ({mean_relevance:.2f}) — batch mostly off-topic"
        elif wide_spread:
            reason = f"wide relevance spread ({spread:.2f}) — some chunks off-topic, prune"
        else:
            reason = (
                f"dense, uniform batch (mean={mean_relevance:.2f}, "
                f"spread={spread:.2f}) — send as-is, skip extra pruning"
            )

        return ContextRoutingDecision(
            should_prune=should_prune,
            mean_relevance=mean_relevance,
            relevance_spread=spread,
            reason=reason,
        )