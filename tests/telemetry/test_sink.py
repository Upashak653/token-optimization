"""
Unit tests for token_optimizer.telemetry.sink.

Each test gets a fresh temp SQLite file (via pytest's tmp_path fixture)
so tests never share state or leave files behind.
"""
import pytest

from token_optimizer.telemetry.models import ModelProvider, PricingTier, TokenUsageRecord
from token_optimizer.telemetry.sink import SQLiteMetricsSink


def make_record(**overrides) -> TokenUsageRecord:
    defaults = dict(
        endpoint_name="test.endpoint",
        provider=ModelProvider.GEMINI,
        model_name="gemini-2.5-flash",
        input_tokens=100,
        output_tokens=50,
    )
    defaults.update(overrides)
    return TokenUsageRecord(**defaults)


@pytest.fixture
def sink(tmp_path):
    db_path = tmp_path / "test_token_usage.db"
    return SQLiteMetricsSink(db_path=db_path)


class TestSchemaInitialization:
    def test_sink_creates_db_file(self, tmp_path):
        db_path = tmp_path / "new.db"
        assert not db_path.exists()
        SQLiteMetricsSink(db_path=db_path)
        assert db_path.exists()

    def test_re_initializing_same_path_does_not_raise(self, tmp_path):
        db_path = tmp_path / "existing.db"
        SQLiteMetricsSink(db_path=db_path)
        SQLiteMetricsSink(db_path=db_path)  # should not raise on re-init


class TestWriteAndReadAll:
    def test_read_all_on_empty_sink_returns_empty_list(self, sink):
        assert sink.read_all() == []

    def test_write_then_read_all_returns_one_record(self, sink):
        record = make_record()
        sink.write(record)
        results = sink.read_all()
        assert len(results) == 1
        assert results[0].record_id == record.record_id

    def test_write_preserves_all_fields(self, sink):
        record = make_record(
            input_tokens=1234,
            output_tokens=567,
            cached_tokens=89,
            cache_write_tokens=12,
            latency_ms=450,
        )
        sink.write(record)
        result = sink.read_all()[0]
        assert result.input_tokens == 1234
        assert result.output_tokens == 567
        assert result.cached_tokens == 89
        assert result.cache_write_tokens == 12
        assert result.latency_ms == 450

    def test_cache_hit_boolean_round_trips_correctly(self, sink):
        record = make_record(cache_hit=True)
        sink.write(record)
        result = sink.read_all()[0]
        assert result.cache_hit is True
        assert isinstance(result.cache_hit, bool)

    def test_multiple_writes_all_readable(self, sink):
        for i in range(5):
            sink.write(make_record(endpoint_name=f"endpoint.{i}"))
        results = sink.read_all()
        assert len(results) == 5

    def test_read_all_ordered_by_timestamp(self, sink):
        r1 = make_record(endpoint_name="first")
        r2 = make_record(endpoint_name="second")
        sink.write(r1)
        sink.write(r2)
        results = sink.read_all()
        timestamps = [r.timestamp for r in results]
        assert timestamps == sorted(timestamps)

    def test_write_with_same_record_id_replaces_not_duplicates(self, sink):
        # INSERT OR REPLACE means writing the same record_id twice
        # should result in one row, not two.
        record = make_record()
        sink.write(record)
        sink.write(record)  # same record_id
        results = sink.read_all()
        assert len(results) == 1

    def test_none_latency_round_trips_as_none(self, sink):
        record = make_record(latency_ms=None)
        sink.write(record)
        result = sink.read_all()[0]
        assert result.latency_ms is None

    def test_default_pricing_tier_round_trips_correctly(self, sink):
        # Regression check for the enum-coercion subtlety found in
        # models.py: a record with pricing_tier left at its (unvalidated,
        # in-memory enum) default must still write/read correctly.
        record = make_record()  # pricing_tier not passed
        sink.write(record)
        result = sink.read_all()[0]
        assert result.pricing_tier == PricingTier.STANDARD


class TestReadSince:
    def test_read_since_excludes_earlier_records(self, sink):
        old_record = make_record(endpoint_name="old")
        sink.write(old_record)

        # Use a timestamp string guaranteed to be after old_record's
        # write time (ISO format, far future).
        cutoff = "2999-01-01T00:00:00+00:00"
        results = sink.read_since(cutoff)
        assert results == []

    def test_read_since_includes_records_at_or_after_cutoff(self, sink):
        record = make_record()
        sink.write(record)

        # Use a timestamp far in the past so the record is included.
        cutoff = "2000-01-01T00:00:00+00:00"
        results = sink.read_since(cutoff)
        assert len(results) == 1

    def test_read_since_on_empty_sink_returns_empty_list(self, sink):
        assert sink.read_since("2000-01-01T00:00:00+00:00") == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])