"""
context_optimizer/reversible_compressor.py

Reversible compression: wraps any existing compressor (SemanticCompressor
by default) and additionally stores the FULL ORIGINAL text, keyed by a
retrieval_id, before compressing. If a downstream caller later decides
the compressed version wasn't detailed enough, they can fetch the
original back via that id, rather than the dropped content being gone
forever.

Inspired by Headroom's CCR (Content-Compressed Retrieval) idea: originals
are never deleted, only compressed for the initial send -- compression
becomes a "send less by default, fetch more on demand" pattern instead
of a one-way, irreversible cut. This is a genuinely different tradeoff
from compressor.py's plain SemanticCompressor: storage cost (originals
kept in memory/disk) in exchange for never permanently losing content
that later turns out to matter.

Storage is pluggable via a simple OriginalsStore protocol so callers can
swap in-memory (default, fine for a single-process demo/dev use) for
Redis/SQLite/etc. in production -- same pattern as MetricsSink and
CacheLifecycleManager elsewhere in this project: the interface matters
more than the backing store.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Protocol

from .compressor import CompressionResult, SemanticCompressor


class OriginalsStore(Protocol):
    def put(self, retrieval_id: str, original_text: str) -> None: ...
    def get(self, retrieval_id: str) -> str | None: ...


@dataclass
class InMemoryOriginalsStore:
    """Default store: a plain dict. Fine for a single-process service or
    demo; swap for a Redis/SQLite-backed store behind the same
    put/get interface for a multi-process or persistent deployment."""

    _data: dict[str, str] = field(default_factory=dict)

    def put(self, retrieval_id: str, original_text: str) -> None:
        self._data[retrieval_id] = original_text

    def get(self, retrieval_id: str) -> str | None:
        return self._data.get(retrieval_id)


@dataclass
class ReversibleCompressionResult:
    retrieval_id: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio_pct: float


class ReversibleCompressor:
    """
    Wraps a compressor (anything with a .compress(text, *, token_budget)
    -> CompressionResult method -- SemanticCompressor by default, but
    LLMLinguaCompressor also satisfies this shape) and adds retrieval-id
    bookkeeping around it.
    """

    def __init__(
        self,
        compressor: SemanticCompressor | None = None,
        *,
        store: OriginalsStore | None = None,
    ) -> None:
        self._compressor = compressor or SemanticCompressor()
        self._store = store or InMemoryOriginalsStore()

    def compress(self, text: str, *, token_budget: int) -> ReversibleCompressionResult:
        retrieval_id = str(uuid.uuid4())
        self._store.put(retrieval_id, text)

        result: CompressionResult = self._compressor.compress(text, token_budget=token_budget)

        return ReversibleCompressionResult(
            retrieval_id=retrieval_id,
            compressed_text=result.compressed_text,
            original_tokens=result.original_tokens,
            compressed_tokens=result.compressed_tokens,
            tokens_saved=result.tokens_saved,
            compression_ratio_pct=result.compression_ratio_pct,
        )

    def retrieve_original(self, retrieval_id: str) -> str | None:
        """Fetch the full, uncompressed original text for a prior
        compress() call. Returns None if the id is unknown (never
        compressed, or evicted from the store)."""
        return self._store.get(retrieval_id)