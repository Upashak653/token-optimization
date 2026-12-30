"""
router/persistent_semantic_cache.py

SQLite-backed alternative to SemanticCache's in-memory list. Same public
interface (get/put/stats) so callers (including the FastAPI service's
_state["semantic_cache"]) can swap one for the other with a one-line
change -- no call site needs to know which backing store is in use.

Why this exists: SemanticCache's in-memory entries list is wiped on
every process restart (including every `uvicorn --reload` during dev,
and any real deployment restart) -- this was flagged directly as one of
the concrete "real-world readiness" gaps in this project, alongside
unvalidated defaults and zero production traffic. This module closes
the persistence half of that gap; it does not address the "defaults are
hand-picked, not measured" half, which needs real usage data instead of
more code.

Embeddings are stored as JSON-encoded float lists in a TEXT column --
simple and portable, not the most storage-efficient format, but adequate
at the hundreds-to-low-thousands-of-entries scale this project already
targets (matching SemanticCache's own documented scale assumption).
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .semantic_cache import EmbedFn, cosine_similarity


@dataclass
class PersistentSemanticCache:
    """
    Drop-in replacement for SemanticCache backed by a SQLite file instead
    of an in-memory list. TTL/expiry and similarity-threshold semantics
    are identical to SemanticCache -- only the storage layer differs.
    """

    embed_fn: EmbedFn
    db_path: str | Path = "semantic_cache.db"
    similarity_threshold: float = 0.92
    default_ttl_seconds: float = 3600.0

    def __post_init__(self) -> None:
        self._db_path = str(self.db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache_entries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    ttl_seconds REAL NOT NULL
                )
                """
            )

    def _sweep_expired(self, conn: sqlite3.Connection) -> None:
        now = time.time()
        conn.execute(
            "DELETE FROM semantic_cache_entries WHERE (?  - created_at) > ttl_seconds",
            (now,),
        )

    def get(self, query_text: str) -> str | None:
        """
        Returns the cached response for the most similar stored query
        above similarity_threshold, or None if no entry qualifies (empty
        cache, or best match below threshold). Expired entries are swept
        before comparison, same as SemanticCache.
        """
        with self._connect() as conn:
            self._sweep_expired(conn)
            rows = conn.execute(
                "SELECT embedding_json, response_text FROM semantic_cache_entries"
            ).fetchall()

        if not rows:
            return None

        query_embedding = self.embed_fn(query_text)
        best_score = -1.0
        best_response: str | None = None

        for embedding_json, response_text in rows:
            embedding = json.loads(embedding_json)
            score = cosine_similarity(query_embedding, embedding)
            if score > best_score:
                best_score = score
                best_response = response_text

        if best_response is not None and best_score >= self.similarity_threshold:
            return best_response
        return None

    def put(
        self, query_text: str, response_text: str, *, ttl_seconds: float | None = None
    ) -> None:
        embedding = self.embed_fn(query_text)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_cache_entries
                (query_text, embedding_json, response_text, created_at, ttl_seconds)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    query_text,
                    json.dumps(embedding),
                    response_text,
                    time.time(),
                    ttl_seconds if ttl_seconds is not None else self.default_ttl_seconds,
                ),
            )

    def stats(self) -> dict[str, int]:
        with self._connect() as conn:
            self._sweep_expired(conn)
            count = conn.execute("SELECT COUNT(*) FROM semantic_cache_entries").fetchone()[0]
        return {"active_entries": count}