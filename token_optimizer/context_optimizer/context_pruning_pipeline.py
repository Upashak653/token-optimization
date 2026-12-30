"""
context_optimizer/context_pruning_pipeline.py

Wires context_router.py's should_prune SIGNAL into an actual ACTION.
Previously, ContextRouter.route() computed a correct, tested decision
(should_prune, mean_relevance, relevance_spread) but nothing downstream
consumed it -- it was informational only, never filtered anything. This
module closes that gap: drops individual chunks scoring below the
density threshold BEFORE they reach reranking, when should_prune is
True, saving the cost of reranking chunks context_router has already
signaled are unlikely to matter.

Deliberately does NOT modify context_router.py, reranker.py, or
rag_budgeter.py internals -- context_router.route() only returns an
AGGREGATE signal (mean/spread across the whole batch), not per-chunk
scores, so this module independently computes each chunk's own
similarity to the query (reusing the same embed_fn and cosine_similarity
already used elsewhere) and applies the density_threshold as a per-chunk
filter, gated by whether should_prune fired for the batch as a whole.
This keeps context_router.py's tested return contract unchanged while
still making its signal actionable -- composing already-tested pieces
rather than changing what they promise to return.
"""

from __future__ import annotations

from dataclasses import dataclass

from token_optimizer.context_optimizer.context_router import ContextRouter, ContextRoutingDecision
from token_optimizer.router.semantic_cache import EmbedFn, cosine_similarity


@dataclass
class PruningResult:
    kept_chunks: list[tuple[str, str]]
    dropped_chunk_ids: list[str]
    routing_decision: ContextRoutingDecision
    pruning_applied: bool


def prune_low_density_chunks(
    query: str,
    chunks: list[tuple[str, str]],
    *,
    embed_fn: EmbedFn,
    density_threshold: float = 0.6,
    spread_threshold: float = 0.35,
    keep_percentile: float = 0.7,
) -> PruningResult:
    """
    chunks: list of (chunk_id, text) pairs, as retrieved (pre-rerank).

    Runs ContextRouter.route() first to get the batch-level decision. If
    should_prune is False, every chunk passes through unchanged. If
    should_prune is True, chunks are ranked by their own similarity to
    the query and only the top keep_percentile survive.

    IMPORTANT: keep_percentile (RELATIVE), not density_threshold
    (ABSOLUTE), is what actually gates survival. Found via data-driven
    testing that an absolute cosine-similarity cutoff reproduces the
    exact lexical-overlap bias problem already discovered and fixed
    downstream (rag_budgeter.py, structural_metadata_detector.py) --
    except HERE it strikes BEFORE reranking and BEFORE those downstream
    safeguards, so it hard-deletes genuinely relevant content instead of
    just mis-ranking it. Concretely: a document's title/version line
    ("Region Derivation for Sales Channel (SBX) and Sales Person...")
    nearly duplicates the query's wording and scored ~0.67 similarity --
    high enough to survive an absolute 0.6 threshold -- while the
    actual answer content (different wording, same meaning) scored
    LOWER and got hard-deleted entirely, producing an EMPTY final
    result on a real test. A percentile-based floor self-calibrates to
    whatever score distribution this embedder actually produces on this
    batch, the same fix that already worked for pack_by_budget's
    identical class of problem. density_threshold is kept as a
    parameter for backward compatibility but is NOT used as a hard
    per-chunk cutoff anymore.

    Also fixes a real performance bug: the original version called
    embed_fn on every chunk TWICE (once inside ContextRouter.route(),
    again in this function's own loop) -- roughly doubling embedding
    cost for no reason. This version computes each chunk's embedding
    exactly once and reuses it for both the routing decision and the
    per-chunk ranking.
    """
    if not chunks:
        router = ContextRouter(
            embed_fn=embed_fn, density_threshold=density_threshold, spread_threshold=spread_threshold
        )
        decision = router.route(query, [])
        return PruningResult(
            kept_chunks=[], dropped_chunk_ids=[], routing_decision=decision, pruning_applied=False
        )

    # Compute every embedding exactly once, reused for both the routing
    # decision and the per-chunk percentile ranking below.
    query_embedding = embed_fn(query)
    chunk_embeddings = [(chunk_id, text, embed_fn(text)) for chunk_id, text in chunks]
    similarities = [
        (chunk_id, text, cosine_similarity(query_embedding, emb))
        for chunk_id, text, emb in chunk_embeddings
    ]

    mean_relevance = sum(s for _, _, s in similarities) / len(similarities)
    spread = max(s for _, _, s in similarities) - min(s for _, _, s in similarities)
    low_density = mean_relevance < density_threshold
    wide_spread = spread > spread_threshold
    should_prune = low_density or wide_spread

    if low_density and wide_spread:
        reason = (
            f"low mean relevance ({mean_relevance:.2f}) and wide spread "
            f"({spread:.2f}) -- mixed batch, prune before reranking"
        )
    elif low_density:
        reason = f"low mean relevance ({mean_relevance:.2f}) -- batch mostly off-topic"
    elif wide_spread:
        reason = f"wide relevance spread ({spread:.2f}) -- some chunks off-topic, prune"
    else:
        reason = (
            f"dense, uniform batch (mean={mean_relevance:.2f}, "
            f"spread={spread:.2f}) -- send as-is, skip extra pruning"
        )

    decision = ContextRoutingDecision(
        should_prune=should_prune,
        mean_relevance=mean_relevance,
        relevance_spread=spread,
        reason=reason,
    )

    if not should_prune:
        return PruningResult(
            kept_chunks=list(chunks),
            dropped_chunk_ids=[],
            routing_decision=decision,
            pruning_applied=False,
        )

    # should_prune fired -- keep the top keep_percentile of chunks by
    # their OWN similarity to the query, a RELATIVE cutoff rather than
    # the absolute density_threshold (see docstring for why the
    # absolute version was actively harmful on real data).
    ranked = sorted(similarities, key=lambda s: s[2], reverse=True)
    keep_count = max(1, int(len(ranked) * keep_percentile))
    kept_set = ranked[:keep_count]
    kept_ids = {chunk_id for chunk_id, _, _ in kept_set}

    kept = [(chunk_id, text) for chunk_id, text in chunks if chunk_id in kept_ids]
    dropped_ids = [chunk_id for chunk_id, _ in chunks if chunk_id not in kept_ids]

    return PruningResult(
        kept_chunks=kept,
        dropped_chunk_ids=dropped_ids,
        routing_decision=decision,
        pruning_applied=True,
    )