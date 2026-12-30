"""
context_optimizer/persistent_cache_manager.py

SQLite-backed alternative to CacheLifecycleManager's in-memory dict.
Same public interface (fingerprint_context/should_cache/get_active_handle/
register/evict/sweep_expired) so callers -- including the FastAPI
service's _state["gemini_cache_manager"] -- can swap one for the other
with a one-line change.

Why this exists: same reasoning as persistent_semantic_cache.py --
CacheLifecycleManager's in-memory _handles dict is wiped on every
process restart, which was flagged as one of the concrete "real-world
readiness" gaps in this project (alongside SemanticCache's own in-memory
limitation, already fixed). In production this matters specifically
because a real Gemini server-side cache object can persist for its full
TTL on Google's side even if THIS process restarts -- without durable
local bookkeeping, a restarted process has no way to know a still-valid
provider cache already exists, and will end up re-creating (and
re-paying for) a cache that didn't need to be recreated.

datetime fields are stored as ISO-format strings (SQLite has no native
datetime type) and re-parsed on read -- same general pattern as
telemetry/sink.py's TokenUsageRecord.timestamp handling elsewhere in
this project.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from token_optimizer.core.hashing import normalize_for_hashing, sha256_fingerprint

MIN_CACHEABLE_TOKENS = 32_768
DEFAULT_TTL_MINUTES = 60


@dataclass
class CacheHandle:
    """Same shape as cache_manager.CacheHandle -- kept as an independent
    definition rather than importing the in-memory version's dataclass,
    so this module has no hidden coupling to the in-memory
    implementation's internals; only the PUBLIC INTERFACE needs to
    match for callers to swap between them."""

    cache_key: str
    provider_cache_name: str | None = None
    token_count: int = 0
    created_at: datetime = None  # type: ignore[assignment]
    ttl_minutes: int = DEFAULT_TTL_MINUTES

    def __post_init__(self) -> None:
        if self.created_at is None:
            self.created_at = datetime.now(timezone.utc)

    @property
    def expires_at(self) -> datetime:
        return self.created_at + timedelta(minutes=self.ttl_minutes)

    @property
    def is_expired(self) -> bool:
        return datetime.now(timezone.utc) >= self.expires_at

    @property
    def is_active(self) -> bool:
        return self.provider_cache_name is not None and not self.is_expired


class PersistentCacheLifecycleManager:
    """
    Drop-in replacement for CacheLifecycleManager backed by SQLite
    instead of an in-memory dict. Same method names/signatures/return
    types, so any code currently doing
    `_state["gemini_cache_manager"] = CacheLifecycleManager()` can swap
    to this class unchanged elsewhere.
    """

    def __init__(self, db_path: str | Path = "gemini_cache_manager.db") -> None:
        self._db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_handles (
                    cache_key TEXT PRIMARY KEY,
                    provider_cache_name TEXT,
                    token_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    ttl_minutes INTEGER NOT NULL
                )
                """
            )

    @staticmethod
    def fingerprint_context(context_text: str) -> str:
        """Identical logic to CacheLifecycleManager.fingerprint_context
        -- same normalize-then-hash pattern, reusing core.hashing."""
        return sha256_fingerprint(normalize_for_hashing(context_text))

    def should_cache(self, token_count: int) -> bool:
        return token_count >= MIN_CACHEABLE_TOKENS

    def _row_to_handle(self, row: tuple) -> CacheHandle:
        cache_key, provider_cache_name, token_count, created_at_iso, ttl_minutes = row
        return CacheHandle(
            cache_key=cache_key,
            provider_cache_name=provider_cache_name,
            token_count=token_count,
            created_at=datetime.fromisoformat(created_at_iso),
            ttl_minutes=ttl_minutes,
        )

    def get_active_handle(self, cache_key: str) -> CacheHandle | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT cache_key, provider_cache_name, token_count, created_at, ttl_minutes "
                "FROM cache_handles WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()

            if row is None:
                return None

            handle = self._row_to_handle(row)
            if handle.is_expired:
                conn.execute("DELETE FROM cache_handles WHERE cache_key = ?", (cache_key,))
                return None
            return handle

    def register(
        self,
        cache_key: str,
        provider_cache_name: str,
        token_count: int,
        ttl_minutes: int = DEFAULT_TTL_MINUTES,
    ) -> CacheHandle:
        handle = CacheHandle(
            cache_key=cache_key,
            provider_cache_name=provider_cache_name,
            token_count=token_count,
            ttl_minutes=ttl_minutes,
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO cache_handles
                (cache_key, provider_cache_name, token_count, created_at, ttl_minutes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    handle.cache_key,
                    handle.provider_cache_name,
                    handle.token_count,
                    handle.created_at.isoformat(),
                    handle.ttl_minutes,
                ),
            )
        return handle

    def evict(self, cache_key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM cache_handles WHERE cache_key = ?", (cache_key,))

    def sweep_expired(self) -> int:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT cache_key, provider_cache_name, token_count, created_at, ttl_minutes "
                "FROM cache_handles"
            ).fetchall()

            expired_keys = [
                row[0] for row in rows if self._row_to_handle(row).is_expired
            ]
            for key in expired_keys:
                conn.execute("DELETE FROM cache_handles WHERE cache_key = ?", (key,))

        return len(expired_keys)