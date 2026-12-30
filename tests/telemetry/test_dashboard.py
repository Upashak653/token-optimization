"""
Unit tests for token_optimizer.telemetry.dashboard.

Includes a test pinning the design gap found while exploring pricing.py:
summarize() propagates PricingNotFoundError from any single unregistered
model rather than skipping/logging it, so one bad record currently
crashes the whole aggregation. This is documented as a KNOWN characteristic
via an explicit test, not silently patched - whether it should fail-fast
or skip-and-continue is a product decision, not a bug fix call.
"""
import pytest

from token_optimizer.telemetry.dashboard import (
    UsageSummary,
    print_report,
    summarize,
    summarize_by_endpoint,
    summarize_by_model,
)
from token_optimizer.telemetry.models import ModelProvider, TokenUsageRecord
from token_optimizer.telemetry.pricing import PricingNotFoundError
from token_optimizer.telemetry.sink import MetricsSink


def make_record(**overrides) -> TokenUsageRecord:
    defaults = dict(
        endpoint_name="test.endpoint",
        provider=ModelProvider.GEMINI,
        model_name="gemini-2.5-flash",
        input_tokens=1_000_000,
        output_tokens=100_000,
    )
    defaults.update(overrides)
    return TokenUsageRecord(**defaults)


class FakeSink(MetricsSink):
    def __init__(self, records):
        self._records = records

    def write(self, record):
        self._records.append(record)

    def read_all(self):
        return list(self._records)

    def read_since(self, since_iso):
        return list(self._records)


# --- UsageSummary properties --------------------------------------------------

class TestUsageSummaryProperties:
    def test_cache_hit_rate_zero_requests_returns_zero(self):
        summary = UsageSummary()
        assert summary.cache_hit_rate == 0.0

    def test_cache_hit_rate_computed_correctly(self):
        summary = UsageSummary(total_requests=4, cache_hit_count=1)
        assert summary.cache_hit_rate == 0.25

    def test_total_tokens_sums_input_and_output(self):
        summary = UsageSummary(total_input_tokens=100, total_output_tokens=50)
        assert summary.total_tokens == 150

    def test_cost_reduction_pct_zero_when_naive_cost_zero(self):
        summary = UsageSummary(total_cost_usd=0.0, total_savings_usd=0.0)
        assert summary.cost_reduction_pct == 0.0

    def test_cost_reduction_pct_computed_correctly(self):
        summary = UsageSummary(total_cost_usd=0.075, total_savings_usd=0.025)
        # naive = 0.1, savings/naive = 25%
        assert summary.cost_reduction_pct == 25.0


# --- summarize -----------------------------------------------------------------

class TestSummarize:
    def test_empty_list_returns_zeroed_summary(self):
        summary = summarize([])
        assert summary.total_requests == 0
        assert summary.total_cost_usd == 0.0

    def test_single_record_counted_correctly(self):
        record = make_record(input_tokens=1_000_000, output_tokens=100_000)
        summary = summarize([record])
        assert summary.total_requests == 1
        assert summary.total_input_tokens == 1_000_000
        assert summary.total_output_tokens == 100_000

    def test_multiple_records_accumulate(self):
        records = [make_record(input_tokens=100, output_tokens=50) for _ in range(3)]
        summary = summarize(records)
        assert summary.total_requests == 3
        assert summary.total_input_tokens == 300

    def test_cache_hit_count_tallies_correctly(self):
        records = [
            make_record(cache_hit=True),
            make_record(cache_hit=True),
            make_record(cache_hit=False),
        ]
        summary = summarize(records)
        assert summary.cache_hit_count == 2

    def test_total_cost_reflects_pricing(self):
        record = make_record(input_tokens=1_000_000, output_tokens=100_000, cached_tokens=0)
        summary = summarize([record])
        # gemini-2.5-flash standard: 1M@0.075 + 100k@0.30 = 0.105
        assert summary.total_cost_usd == pytest.approx(0.105, abs=1e-6)

    def test_unregistered_model_raises_and_propagates(self):
        # Documents the current fail-fast behavior: one bad record's
        # PricingNotFoundError is NOT caught inside summarize(), it
        # propagates straight out. If this should instead skip bad
        # records, that's a deliberate design change to make later, not
        # something this test silently assumes.
        good_record = make_record(model_name="gemini-2.5-flash")
        bad_record = make_record(model_name="totally-unregistered-model-xyz")
        with pytest.raises(PricingNotFoundError):
            summarize([good_record, bad_record])


# --- summarize_by_model / summarize_by_endpoint ---------------------------------

class TestSummarizeByModel:
    def test_groups_records_by_model_name(self):
        records = [
            make_record(model_name="gemini-2.5-flash"),
            make_record(model_name="gemini-2.5-flash"),
            make_record(model_name="gemini-2.5-pro"),
        ]
        grouped = summarize_by_model(records)
        assert set(grouped.keys()) == {"gemini-2.5-flash", "gemini-2.5-pro"}
        assert grouped["gemini-2.5-flash"].total_requests == 2
        assert grouped["gemini-2.5-pro"].total_requests == 1

    def test_empty_list_returns_empty_dict(self):
        assert summarize_by_model([]) == {}


class TestSummarizeByEndpoint:
    def test_groups_records_by_endpoint_name(self):
        records = [
            make_record(endpoint_name="chat.answer"),
            make_record(endpoint_name="chat.answer"),
            make_record(endpoint_name="search.query"),
        ]
        grouped = summarize_by_endpoint(records)
        assert set(grouped.keys()) == {"chat.answer", "search.query"}
        assert grouped["chat.answer"].total_requests == 2

    def test_empty_list_returns_empty_dict(self):
        assert summarize_by_endpoint([]) == {}


# --- print_report ----------------------------------------------------------------

class TestPrintReport:
    def test_print_report_does_not_raise_on_empty_sink(self, capsys):
        sink = FakeSink([])
        print_report(sink)  # should not raise
        captured = capsys.readouterr()
        assert "TOKEN OPTIMIZATION REPORT" in captured.out

    def test_print_report_shows_correct_request_count(self, capsys):
        records = [make_record() for _ in range(3)]
        sink = FakeSink(records)
        print_report(sink)
        captured = capsys.readouterr()
        assert "Total requests        : 3" in captured.out


if __name__ == "__main__":
    pytest.main([__file__, "-v"])