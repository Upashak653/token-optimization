"""
context_optimizer/retrieval_confidence.py

Retrieval self-consistency check: given the top-K retrieved chunks for a
query, measures how much they agree with EACH OTHER (not with the
query) as a confidence signal. Tightly clustered results suggest the
retrieval converged on a coherent answer; scattered results suggest an
ambiguous query, weak retrieval, or -- important limitation, see below --
a genuinely multi-topic query that legitimately needs diverse chunks.

Distinct from context_router.py's mean-relevance check: context_router
asks "are these chunks relevant to the QUERY". This module asks "do
these chunks agree WITH EACH OTHER", which is a different question --
a batch can be uniformly on-topic (high context_router relevance) while
still being internally scattered (e.g. two equally-relevant but
distinct facets of a comparison query), or vice versa.

Uses a CENTROID approach (each chunk's similarity to the average
embedding of the batch) rather than all-pairs similarity: O(k) embedding
comparisons instead of O(k^2), and conceptually cleaner ("does this
chunk agree with the group consensus" vs. an average of pairwise scores
that's harder to reason about intuitively).

Known limitation (do not silently ignore when using this signal): a
query like "compare X and Y" SHOULD legitimately retrieve chunks about
two different topics. Low centroid agreement there is correct retrieval
behavior, not a retrieval failure -- this module cannot distinguish
"scattered because ambiguous/wrong" from "scattered because the query
genuinely needs multiple facets" on its own. Combine with
context_router's relevance signal (high query-relevance + low mutual
agreement suggests a legitimate multi-facet query, not a bad retrieval)
rather than trusting this signal in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass

from token_optimizer.router.semantic_cache import EmbedFn, cosine_similarity


@dataclass
class RetrievalConfidence:
    mean_similarity_to_centroid: float
    is_confident: bool
    reason: str


def _centroid(vectors: list[list[float]]) -> list[float]:
    dim = len(vectors[0])
    sums = [0.0] * dim
    for v in vectors:
        for i, x in enumerate(v):
            sums[i] += x
    return [s / len(vectors) for s in sums]


def assess_retrieval_confidence(
    chunks: list[tuple[str, str]],
    *,
    embed_fn: EmbedFn,
    confidence_threshold: float = 0.75,
) -> RetrievalConfidence:
    """
    chunks: list of (chunk_id, text) pairs -- typically the top-K results
    from a retrieval step, BEFORE reranking/budgeting.

    Returns the mean similarity of each chunk's embedding to the batch's
    centroid embedding, plus a threshold-based confidence flag. See
    module docstring for the "multi-facet query" limitation before
    treating a low score as a definite retrieval failure.

    Fewer than 2 chunks trivially returns full confidence (nothing to
    disagree with).
    """
    if len(chunks) < 2:
        return RetrievalConfidence(
            mean_similarity_to_centroid=1.0,
            is_confident=True,
            reason="fewer than 2 chunks -- nothing to compare, trivially confident",
        )

    embeddings = [embed_fn(text) for _, text in chunks]
    centroid = _centroid(embeddings)

    similarities = [cosine_similarity(e, centroid) for e in embeddings]
    mean_similarity = sum(similarities) / len(similarities)

    is_confident = mean_similarity >= confidence_threshold

    if is_confident:
        reason = (
            f"chunks agree with each other (mean similarity to centroid "
            f"{mean_similarity:.2f} >= threshold {confidence_threshold:.2f}) "
            f"-- retrieval looks coherent"
        )
    else:
        reason = (
            f"chunks are scattered (mean similarity to centroid "
            f"{mean_similarity:.2f} < threshold {confidence_threshold:.2f}) "
            f"-- could mean weak/ambiguous retrieval, OR a legitimate "
            f"multi-facet query (e.g. a comparison) that needs diverse "
            f"chunks; check query-relevance separately before treating "
            f"this as a failure"
        )

    return RetrievalConfidence(
        mean_similarity_to_centroid=mean_similarity,
        is_confident=is_confident,
        reason=reason,
    )