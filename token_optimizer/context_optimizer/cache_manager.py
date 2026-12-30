"""
context_optimizer/cache_manager.py

Manages Gemini's server-side context caching (the "TPU KV-Cache"). Gemini
requires a minimum token count (currently 32,768 for cached content) before
a cache object is worth creating — below that, the cache overhead isn't
justified. This module:

  1. Sanitizes/fingerprints a context block (via core.hashing) so identical
     static content maps to a stable cache key.
  2. Decides whether a given context is large enough to bother caching.
  3. Tracks cache handles + TTL locally, so callers don't have to re-derive
     "is my cache still alive" logic at every call site.

This module does NOT call the Gemini SDK directly — it manages the
decision + bookkeeping layer. Wire the actual
`client.caches.create(...)` / `client.caches.get(...)` calls in your
provider client (core/client.py), using this module to decide *whether*
and *under what key* to do so.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from token_optimizer.core.hashing import normalize_for_hashing, sha256_fingerprint

# Gemini's mandatory minimum token count to create a server-side cache.
# Below this, caching overhead isn't worth it — send the content plain.
MIN_CACHEABLE_TOKENS = 32_768

DEFAULT_TTL_MINUTES = 60


@dataclass
class CacheHandle:
    """Local record of a server-side cache object's lifecycle."""

    cache_key: str  # our fingerprint, not the provider's cache name
    provider_cache_name: str | None = None  # set once client.caches.create() succeeds
    token_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ttl_minutes: int = DEFAULT_TTL_MINUTES

    @property
    def expires_at(self) -> datetime:
        return self.created_at + timedelta(minutes=self.ttl_minutes)

    @property
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at

    @property
    def is_active(self) -> bool:
        return self.provider_cache_name is not None and not self.is_expired


class CacheLifecycleManager:
    """
    In-memory registry of active cache handles, keyed by content
    fingerprint. Swap the storage dict for Redis if you need this shared
    across multiple app instances — same reasoning as MetricsSink: the
    interface (get/register/evict) matters more than the backing store.
    """

    def __init__(self) -> None:
        self._handles: dict[str, CacheHandle] = {}

    @staticmethod
    def fingerprint_context(context_text: str) -> str:
        """Stable key for a static context block. Callers must sanitize
        with the SAME normalization every time or identical content will
        silently produce different keys — that's why normalization lives
        in core.hashing, not duplicated per call site."""
        return sha256_fingerprint(normalize_for_hashing(context_text))

    def should_cache(self, token_count: int) -> bool:
        """Gate: is this context worth the round-trip to create a cache?"""
        return token_count >= MIN_CACHEABLE_TOKENS

    def get_active_handle(self, cache_key: str) -> CacheHandle | None:
        handle = self._handles.get(cache_key)
        if handle is None:
            return None
        if handle.is_expired:
            del self._handles[cache_key]
            return None
        return handle

    def register(
        self,
        cache_key: str,
        provider_cache_name: str,
        token_count: int,
        ttl_minutes: int = DEFAULT_TTL_MINUTES,
    ) -> CacheHandle:
        """Call this right after client.caches.create() succeeds."""
        handle = CacheHandle(
            cache_key=cache_key,
            provider_cache_name=provider_cache_name,
            token_count=token_count,
            ttl_minutes=ttl_minutes,
        )
        self._handles[cache_key] = handle
        return handle

    def evict(self, cache_key: str) -> None:
        self._handles.pop(cache_key, None)

    def sweep_expired(self) -> int:
        """Remove expired handles from the local registry. Doesn't delete
        the provider-side cache object (it expires there on its own TTL) —
        this just keeps our bookkeeping from growing unbounded."""
        expired = [k for k, h in self._handles.items() if h.is_expired]
        for k in expired:
            del self._handles[k]
        return len(expired)