"""
router/semantic_cache.py

Fast-path memory layer: before calling the LLM, check whether a
semantically similar query was already answered recently. If so, serve
the cached response and skip the API call entirely — this is the only
optimization in the whole system that can eliminate a call's cost
completely, not just reduce it.

Embedding generation is injected (embed_fn), same pattern as
history_compressor's summarize_fn — this module doesn't own model
selection. Use a CHEAP embedding model/local model for this; an expensive
embedding call on every request to save an occasional cache hit can net
negative if your cache hit rate is low.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

EmbedFn = Callable[[str], list[float]]


@dataclass
class CacheEntry:
    query_text: str
    embedding: list[float]
    response_text: str
    created_at: float = field(default_factory=time.monotonic)
    ttl_seconds: float = 3600.0

    @property
    def is_expired(self) -> bool:
        return (time.monotonic() - self.created_at) > self.ttl_seconds


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Embedding dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class SemanticCache:
    """
    In-memory overlay, linear scan over entries. Fine for hundreds-to-low
    thousands of cached entries (typical for a single app's FAQ-shaped
    query distribution). If you need this at real scale, swap the
    entries list for a proper vector index (e.g. your existing Supabase
    pgvector setup) behind the same get/put interface — don't rewrite
    call sites.
    """

    def __init__(
        self,
        embed_fn: EmbedFn,
        *,
        similarity_threshold: float = 0.92,
        default_ttl_seconds: float = 3600.0,
    ) -> None:
        self._embed_fn = embed_fn
        self._entries: list[CacheEntry] = []
        self._similarity_threshold = similarity_threshold
        self._default_ttl_seconds = default_ttl_seconds

    def _sweep_expired(self) -> None:
        self._entries = [e for e in self._entries if not e.is_expired]

    def get(self, query_text: str) -> str | None:
        """Returns the cached response if a sufficiently similar query
        exists and hasn't expired, else None (caller should call the LLM
        and then .put() the result)."""
        self._sweep_expired()
        if not self._entries:
            return None

        query_embedding = self._embed_fn(query_text)
        best_score = -1.0
        best_entry: CacheEntry | None = None
        for entry in self._entries:
            score = cosine_similarity(query_embedding, entry.embedding)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= self._similarity_threshold:
            return best_entry.response_text
        return None

    def put(self, query_text: str, response_text: str, *, ttl_seconds: float | None = None) -> None:
        embedding = self._embed_fn(query_text)
        self._entries.append(
            CacheEntry(
                query_text=query_text,
                embedding=embedding,
                response_text=response_text,
                ttl_seconds=ttl_seconds or self._default_ttl_seconds,
            )
        )

    def stats(self) -> dict[str, int]:
        self._sweep_expired()
        return {"active_entries": len(self._entries)}