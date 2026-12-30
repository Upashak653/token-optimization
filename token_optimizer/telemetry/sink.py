"""
telemetry/sink.py

Storage layer for TokenUsageRecord. Defined behind an abstract interface
so the decorator never knows or cares whether records land in SQLite,
Postgres, or BigQuery — swap the sink, not the call sites.
"""

from __future__ import annotations

import json
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path

from .models import TokenUsageRecord


class MetricsSink(ABC):
    @abstractmethod
    def write(self, record: TokenUsageRecord) -> None: ...

    @abstractmethod
    def read_all(self) -> list[TokenUsageRecord]: ...

    @abstractmethod
    def read_since(self, since_iso: str) -> list[TokenUsageRecord]: ...


class SQLiteMetricsSink(MetricsSink):
    """
    Minimal, dependency-free default sink. Good enough for local dev and
    single-instance deployments. Swap for a Postgres/BigQuery sink behind
    the same MetricsSink interface when you need multi-writer concurrency
    or SQL analytics at scale — no other module changes.
    """

    def __init__(self, db_path: str | Path = "token_usage.db") -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS token_usage (
                    record_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    endpoint_name TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    cached_tokens INTEGER NOT NULL,
                    cache_write_tokens INTEGER NOT NULL,
                    pricing_tier TEXT NOT NULL,
                    cache_hit INTEGER NOT NULL,
                    latency_ms INTEGER
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_timestamp ON token_usage(timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_endpoint ON token_usage(endpoint_name)"
            )

    def write(self, record: TokenUsageRecord) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO token_usage VALUES
                (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.record_id,
                    record.timestamp.isoformat(),
                    record.endpoint_name,
                    record.provider,
                    record.model_name,
                    record.input_tokens,
                    record.output_tokens,
                    record.cached_tokens,
                    record.cache_write_tokens,
                    record.pricing_tier,
                    int(record.cache_hit),
                    record.latency_ms,
                ),
            )

    def _row_to_record(self, row: tuple) -> TokenUsageRecord:
        return TokenUsageRecord(
            record_id=row[0],
            timestamp=row[1],
            endpoint_name=row[2],
            provider=row[3],
            model_name=row[4],
            input_tokens=row[5],
            output_tokens=row[6],
            cached_tokens=row[7],
            cache_write_tokens=row[8],
            pricing_tier=row[9],
            cache_hit=bool(row[10]),
            latency_ms=row[11],
        )

    def read_all(self) -> list[TokenUsageRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM token_usage ORDER BY timestamp").fetchall()
        return [self._row_to_record(r) for r in rows]

    def read_since(self, since_iso: str) -> list[TokenUsageRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM token_usage WHERE timestamp >= ? ORDER BY timestamp",
                (since_iso,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]