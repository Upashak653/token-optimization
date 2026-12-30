"""
context_optimizer/rag_budgeter.py

Packs retrieved chunks into a hard token budget, maximizing total
relevance score within that budget — this is a 0/1 knapsack problem, not
"take top-k by count" and not "truncate at the limit". Truncation
mid-chunk is the naive approach and it's actively harmful: it can cut a
chunk off mid-sentence, wasting tokens on an incomplete, low-value
fragment while a smaller-but-complete lower-ranked chunk would have fit.

Token counting here is pluggable — pass a real tokenizer's count function
(e.g. from your provider client) rather than relying on the char/4
estimate, which is only a fallback for quick estimates.

Importance weighting (added): retrieval/rerank scores measure topical
relevance to the query, but say nothing about whether a chunk carries
hard facts (dates, amounts, quotes) vs. generic filler. apply_importance_
weighting blends an ImportanceScorer signal into relevance_score BEFORE
packing, so pack_by_budget's knapsack logic never has to know importance
scoring exists — it just sees an adjusted relevance_score, same as
before. This keeps the two concerns (packing algorithm vs. what makes a
chunk valuable) fully decoupled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .importance_scorer import ImportanceScorer

DEFAULT_TOKEN_ESTIMATOR: Callable[[str], int] = lambda text: max(len(text) // 4, 1)

# Default blend weights: retrieval relevance still dominates (a chunk
# must be topically on-target first), importance is a secondary boost
# that tie-breaks between similarly-relevant chunks.
DEFAULT_RELEVANCE_WEIGHT = 0.7
DEFAULT_IMPORTANCE_WEIGHT = 0.3


@dataclass
class BudgetedChunk:
    chunk_id: str
    text: str
    relevance_score: float  # from retrieval (BM25/dense/RRF), higher = better
    token_count: int
    importance_score: float | None = None  # populated by apply_importance_weighting
    pre_blend_relevance: float | None = None  # relevance_score BEFORE importance was blended in


@dataclass
class PackingResult:
    packed: list[BudgetedChunk]
    excluded: list[BudgetedChunk]
    total_tokens_used: int
    budget: int

    @property
    def budget_utilization_pct(self) -> float:
        return round((self.total_tokens_used / self.budget) * 100, 1) if self.budget else 0.0


def estimate_tokens(
    chunks: list[tuple[str, str, float]],
    token_counter: Callable[[str], int] = DEFAULT_TOKEN_ESTIMATOR,
) -> list[BudgetedChunk]:
    """
    Convert raw (chunk_id, text, relevance_score) tuples into BudgetedChunk
    with token counts attached. Pass your real tokenizer's count function
    as token_counter for accurate budgeting — the default is a rough
    char/4 estimate only.
    """
    return [
        BudgetedChunk(
            chunk_id=cid, text=text, relevance_score=score, token_count=token_counter(text)
        )
        for cid, text, score in chunks
    ]


def apply_importance_weighting(
    chunks: list[BudgetedChunk],
    *,
    scorer: ImportanceScorer | None = None,
    relevance_weight: float = DEFAULT_RELEVANCE_WEIGHT,
    importance_weight: float = DEFAULT_IMPORTANCE_WEIGHT,
) -> list[BudgetedChunk]:
    """
    Score each chunk's text with ImportanceScorer and blend it into
    relevance_score, returning NEW BudgetedChunk instances (does not
    mutate input) with both importance_score and relevance_score set to
    the blended value.

    A chunk is scored as a whole (not sentence-by-sentence) since chunk
    text here is typically a retrieval unit, not a single sentence —
    ImportanceScorer.score() runs its signal functions against the full
    chunk text, treating it as one unit with index=0, total=1 (no
    position boost, since chunk ordering isn't meaningful pre-packing).

    Original (pre-blend) relevance score is preserved on the returned
    chunk's relevance_score field is OVERWRITTEN with the blended value —
    call this once, right after estimate_tokens, before pack_by_budget.
    """
    scorer = scorer or ImportanceScorer()

    weighted: list[BudgetedChunk] = []
    for chunk in chunks:
        importance = scorer.score(chunk.text).score
        blended = (chunk.relevance_score * relevance_weight) + (
            importance * importance_weight
        )
        weighted.append(
            BudgetedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                relevance_score=blended,
                token_count=chunk.token_count,
                importance_score=importance,
                pre_blend_relevance=chunk.relevance_score,
            )
        )

    return weighted


def pack_by_budget(
    chunks: list[BudgetedChunk],
    *,
    token_budget: int,
    min_relevance: float = 0.0,
    min_relevance_percentile: float | None = None,
    exclude_title_lines: bool = True,
) -> PackingResult:
    """
    Greedy value-density knapsack approximation: sort by
    relevance_score / token_count (information value per token spent),
    then greedily add chunks that still fit the remaining budget.

    exclude_title_lines: hard pre-filter (default True) that removes
    document title/version-header lines BEFORE any relevance floor is
    even applied. Added after data-driven testing on ACME SAP functional
    specs: a document's title/version line naturally repeats the exact
    terminology of any query about that topic (e.g. "Version V.01 - COPA
    Derivation for Partner Function..." scoring 0.673 reranker relevance
    against a query about deriving Partner Function) -- this is REAL
    lexical overlap, not a reranker bug, so no relevance floor (absolute
    or percentile) can reliably filter it out; a title line can
    legitimately outscore a genuinely more useful but differently-worded
    chunk (verified: 0.673 vs 0.111 in one real case, where the
    lower-scoring chunk contained the actual business justification).
    Soft importance-score penalties proved insufficient too (a 15-30%
    blend weight can't overcome that large a relevance gap) -- hence a
    HARD exclusion here, independent of relevance score entirely. Set to
    False for callers who want title/header chunks retained regardless
    (e.g. if a caller's actual query IS about document metadata).

    Two ways to floor out low-relevance chunks before density ranking,
    usable together or separately:

    - min_relevance: an ABSOLUTE cutoff. Fragile across different
      rerankers/datasets -- e.g. BGE-reranker-base's raw scores on one
      real dataset were almost all in the 0.0001-0.11 range, so a "small"
      absolute threshold like 0.01 ended up excluding several genuinely
      relevant chunks, not just filler (found via a full-pipeline stress
      test). Kept for callers who already know their reranker's score
      scale and want an exact cutoff.

    - min_relevance_percentile: a RELATIVE cutoff, e.g. 0.5 keeps only
      the top 50% of candidates by raw relevance, regardless of what the
      absolute numbers look like. This is the more robust default
      recommendation, since it self-calibrates to whatever score
      distribution the current reranker/dataset actually produces,
      instead of needing hand-tuning per reranker. Computed on the SAME
      pre_blend_relevance basis as min_relevance (see below) -- a chunk
      passes if pre_blend_relevance >= the value at that percentile
      across all candidates.

    Both floors are checked against pre_blend_relevance when present
    (i.e. this chunk went through apply_importance_weighting) rather than
    the blended relevance_score -- otherwise a low-relevance, off-topic
    chunk can sneak past either floor just because ImportanceScorer found
    an unrelated hard fact in it (e.g. a sports score's "3-1" reads as a
    numeric entity worth importance credit, even though the chunk has
    nothing to do with the query). Falls back to relevance_score for
    chunks that never went through importance weighting.

    Without any floor, a very short but near-zero-relevance chunk can
    still win a packing slot purely on density math. Defaults (0.0,
    None) preserve original behavior for callers that pass neither.

    This is O(n log n) and gives a good-enough approximation for typical
    RAG chunk counts (tens, not thousands). If chunk counts get large
    enough that exact optimality actually matters, swap in a proper DP
    knapsack solver behind this same function signature — callers don't
    need to know which algorithm is inside.
    """
    if token_budget <= 0:
        return PackingResult(packed=[], excluded=list(chunks), total_tokens_used=0, budget=token_budget)

    title_excluded: list[BudgetedChunk] = []
    if exclude_title_lines:
        # Uses the domain-independent structural detector (key:value
        # density/count, low verb density, short+unpunctuated shape)
        # rather than a keyword list -- the original template-keyword-based
        # is_title_or_header_line() only caught this project's specific
        # SAP FS document template and would silently miss the same bug
        # on a differently-worded document (e.g. a GenAI/ML doc using
        # "Model:", "License:", markdown headers instead of "CR Owner",
        # "Version V.01"). Verified against both domains before this
        # swap -- see test_structural_metadata_detector.py.
        from .structural_metadata_detector import analyze_structural_metadata

        working_chunks = []
        for c in chunks:
            if analyze_structural_metadata(c.text).is_likely_metadata:
                title_excluded.append(c)
            else:
                working_chunks.append(c)
    else:
        working_chunks = list(chunks)

    def _floor_score(c: BudgetedChunk) -> float:
        return c.pre_blend_relevance if c.pre_blend_relevance is not None else c.relevance_score

    effective_min = min_relevance

    if min_relevance_percentile is not None and working_chunks:
        if not (0.0 <= min_relevance_percentile <= 1.0):
            raise ValueError("min_relevance_percentile must be between 0.0 and 1.0")
        scores = sorted(_floor_score(c) for c in working_chunks)
        # Index into the sorted scores at the requested percentile.
        # e.g. percentile=0.5 with 10 scores -> index 5 -> keeps the
        # top 50% (scores at or above the median).
        idx = min(int(len(scores) * min_relevance_percentile), len(scores) - 1)
        percentile_cutoff = scores[idx]
        effective_min = max(effective_min, percentile_cutoff)

    eligible = [c for c in working_chunks if _floor_score(c) >= effective_min]
    below_floor = [c for c in working_chunks if _floor_score(c) < effective_min] + title_excluded

    ranked = sorted(
        eligible,
        key=lambda c: (c.relevance_score / c.token_count) if c.token_count else 0,
        reverse=True,
    )

    packed: list[BudgetedChunk] = []
    excluded: list[BudgetedChunk] = list(below_floor)
    used = 0

    for chunk in ranked:
        if used + chunk.token_count <= token_budget:
            packed.append(chunk)
            used += chunk.token_count
        else:
            excluded.append(chunk)

    return PackingResult(
        packed=packed, excluded=excluded, total_tokens_used=used, budget=token_budget
    )


def adaptive_tier_budget(
    critical: list[BudgetedChunk],
    relevant: list[BudgetedChunk],
    optional: list[BudgetedChunk],
    *,
    total_budget: int,
) -> PackingResult:
    """
    Hierarchical context budgeting: critical chunks are always included
    (if they fit at all), relevant chunks get priority for remaining
    budget, optional chunks only get whatever's left over. This is
    distinct from pack_by_budget's flat value-density ranking — use this
    when chunks have an explicit tier, not just a continuous score.
    """
    packed: list[BudgetedChunk] = []
    excluded: list[BudgetedChunk] = []
    remaining = total_budget

    for tier in (critical, relevant, optional):
        tier_result = pack_by_budget(tier, token_budget=remaining)
        packed.extend(tier_result.packed)
        excluded.extend(tier_result.excluded)
        remaining -= tier_result.total_tokens_used

    return PackingResult(
        packed=packed,
        excluded=excluded,
        total_tokens_used=total_budget - remaining,
        budget=total_budget,
    )