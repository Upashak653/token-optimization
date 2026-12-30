"""
telemetry/dashboard.py

Aggregation queries over stored TokenUsageRecords. This is the "Financial
ROI Dashboard Core" — pure functions over a list of records, no I/O of its
own, so it's trivially testable and reusable from a CLI, a FastAPI route,
or a notebook.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .models import TokenUsageRecord
from .pricing import calculate_cost_usd, calculate_savings_usd
from .sink import MetricsSink


@dataclass
class UsageSummary:
    total_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    total_cost_usd: float = 0.0
    total_savings_usd: float = 0.0
    cache_hit_count: int = 0

    @property
    def cache_hit_rate(self) -> float:
        if self.total_requests == 0:
            return 0.0
        return round(self.cache_hit_count / self.total_requests, 4)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def cost_reduction_pct(self) -> float:
        """Savings as a % of what cost would have been without caching."""
        naive_cost = self.total_cost_usd + self.total_savings_usd
        if naive_cost == 0:
            return 0.0
        return round((self.total_savings_usd / naive_cost) * 100, 2)


@dataclass
class PerModelSummary:
    by_model: dict[str, UsageSummary] = field(default_factory=lambda: defaultdict(UsageSummary))


def summarize(records: list[TokenUsageRecord]) -> UsageSummary:
    summary = UsageSummary()
    for r in records:
        summary.total_requests += 1
        summary.total_input_tokens += r.input_tokens
        summary.total_output_tokens += r.output_tokens
        summary.total_cached_tokens += r.cached_tokens
        summary.total_cost_usd += calculate_cost_usd(r)
        summary.total_savings_usd += calculate_savings_usd(r)
        if r.cache_hit:
            summary.cache_hit_count += 1

    summary.total_cost_usd = round(summary.total_cost_usd, 6)
    summary.total_savings_usd = round(summary.total_savings_usd, 6)
    return summary


def summarize_by_model(records: list[TokenUsageRecord]) -> dict[str, UsageSummary]:
    grouped: dict[str, list[TokenUsageRecord]] = defaultdict(list)
    for r in records:
        grouped[r.model_name].append(r)
    return {model: summarize(recs) for model, recs in grouped.items()}


def summarize_by_endpoint(records: list[TokenUsageRecord]) -> dict[str, UsageSummary]:
    grouped: dict[str, list[TokenUsageRecord]] = defaultdict(list)
    for r in records:
        grouped[r.endpoint_name].append(r)
    return {ep: summarize(recs) for ep, recs in grouped.items()}


def print_report(sink: MetricsSink) -> None:
    """Quick CLI-style report — good enough before a real dashboard UI exists."""
    records = sink.read_all()
    s = summarize(records)

    print("=" * 44)
    print("      TOKEN OPTIMIZATION REPORT")
    print("=" * 44)
    print(f"Total requests        : {s.total_requests}")
    print(f"Total input tokens    : {s.total_input_tokens:,}")
    print(f"Total output tokens   : {s.total_output_tokens:,}")
    print(f"Total cached tokens   : {s.total_cached_tokens:,}")
    print(f"Total cost            : ${s.total_cost_usd:.6f}")
    print(f"Total savings         : ${s.total_savings_usd:.6f}")
    print(f"Cost reduction        : {s.cost_reduction_pct}%")
    print(f"Cache hit rate        : {s.cache_hit_rate * 100:.1f}%")
    print("=" * 44)