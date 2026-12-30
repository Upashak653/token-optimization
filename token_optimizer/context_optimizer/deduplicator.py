"""
context_optimizer/deduplicator.py

Evaluates a list of retrieved RAG chunks and removes duplicates/near-
duplicates before they're serialized into a prompt. Two-stage pipeline:

  1. Exact dedup (cheap): SHA-256 on normalized text — catches identical
     chunks from overlapping retrieval or re-chunked duplicate documents.
  2. Near-dup dedup (cheap, still no embeddings): SimHash — catches
     paraphrased/overlapping chunks that aren't byte-identical.

Deliberately does NOT call an embedding model here. Per the architecture
principle: don't make every optimization step depend on an LLM/embedding
call, or you erode the savings you're trying to create. SimHash catches
the large majority of RAG overlap (adjacent chunks, re-ingested docs)
without that cost. If you need true semantic dedup (different wording,
same meaning), that's a distinct, more expensive strategy — add it as an
opt-in stage, not the default.
"""

from __future__ import annotations

from dataclasses import dataclass

from token_optimizer.core.hashing import (
    is_near_duplicate,
    normalize_for_hashing,
    sha256_fingerprint,
)


@dataclass
class Chunk:
    """Minimal shape the deduplicator needs. Adapt/extend to your actual
    RAG chunk type (e.g. wrap your Supabase pgvector row) at the call site
    rather than forcing this to know about your retrieval layer."""

    chunk_id: str
    text: str
    score: float = 0.0  # retrieval relevance score, used as a tie-breaker


@dataclass
class DeduplicationResult:
    kept: list[Chunk]
    dropped: list[Chunk]
    exact_duplicates_removed: int
    near_duplicates_removed: int

    @property
    def tokens_estimate_saved(self) -> int:
        """Rough estimate (chars/4) — swap for a real tokenizer count
        upstream if you need exact numbers; this is for quick visibility."""
        return sum(len(c.text) for c in self.dropped) // 4


def deduplicate_chunks(
    chunks: list[Chunk],
    *,
    near_dup_threshold_bits: int = 10,
) -> DeduplicationResult:
    """
    Chunks are processed in the order given — pass them pre-sorted by
    retrieval score (highest relevance first) so that when a duplicate
    pair is found, the higher-scoring chunk is the one kept.
    """
    kept: list[Chunk] = []
    kept_normalized: list[str] = []
    dropped: list[Chunk] = []
    seen_hashes: set[str] = set()
    exact_removed = 0
    near_removed = 0

    for chunk in chunks:
        normalized = normalize_for_hashing(chunk.text)
        fingerprint = sha256_fingerprint(normalized)

        if fingerprint in seen_hashes:
            dropped.append(chunk)
            exact_removed += 1
            continue

        is_dup = False
        for kept_chunk in kept:
            if is_near_duplicate(
                chunk.text, kept_chunk.text, threshold_bits=near_dup_threshold_bits
            ):
                is_dup = True
                break

        if is_dup:
            dropped.append(chunk)
            near_removed += 1
            continue

        seen_hashes.add(fingerprint)
        kept.append(chunk)
        kept_normalized.append(normalized)

    return DeduplicationResult(
        kept=kept,
        dropped=dropped,
        exact_duplicates_removed=exact_removed,
        near_duplicates_removed=near_removed,
    )