"""
Unit tests for token_optimizer.context_optimizer.toon_compressor.

Uses the REAL toon-llm library (not mocked), since the whole point is
verifying actual TOON encoding output and measured token reduction, not
just our own dispatch logic. Skips gracefully if toon-llm isn't
installed.
"""
import json

import pytest

try:
    from toon import encode as _toon_encode  # noqa: F401

    _TOON_AVAILABLE = True
except ImportError:
    _TOON_AVAILABLE = False

pytestmark = pytest.mark.skipif(not _TOON_AVAILABLE, reason="toon-llm not installed")

from token_optimizer.context_optimizer.toon_compressor import (
    compress_json_toon,
    is_toon_eligible,
)


# --- is_toon_eligible ----------------------------------------------------------

class TestIsToonEligible:
    def test_uniform_object_array_is_eligible(self):
        data = [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]
        assert is_toon_eligible(data) is True

    def test_empty_array_is_not_eligible(self):
        assert is_toon_eligible([]) is False

    def test_array_of_plain_strings_is_not_eligible(self):
        assert is_toon_eligible(["a", "b", "c"]) is False

    def test_array_with_mismatched_keys_is_not_eligible(self):
        data = [{"id": 1, "name": "a"}, {"id": 2, "different_key": "b"}]
        assert is_toon_eligible(data) is False

    def test_single_flat_dict_is_not_eligible(self):
        assert is_toon_eligible({"a": 1, "b": 2}) is False

    def test_dict_with_nested_uniform_array_is_eligible(self):
        data = {"items": [{"id": 1, "name": "a"}, {"id": 2, "name": "b"}]}
        assert is_toon_eligible(data) is True

    def test_dict_with_nested_non_uniform_array_is_not_eligible(self):
        data = {"items": [{"id": 1}, {"different": "shape"}]}
        assert is_toon_eligible(data) is False

    def test_deeply_nested_non_uniform_structure_is_not_eligible(self):
        data = {"a": {"b": {"c": [1, "two", {"three": 3}]}}}
        assert is_toon_eligible(data) is False


# --- compress_json_toon -----------------------------------------------------

class TestCompressJsonToon:
    def test_uniform_array_uses_toon_and_reduces_tokens(self):
        data = {"items": [{"id": i, "name": f"item{i}", "status": "active"} for i in range(1, 13)]}
        text = json.dumps(data)
        result = compress_json_toon(text, token_budget=1000)
        assert result.compressed_tokens < result.original_tokens
        assert "[12]" in result.compressed_text  # TOON's length marker

    def test_uniform_array_achieves_meaningful_reduction(self):
        # Measured on this exact shape: 60%+ reduction, matching
        # published TOON benchmarks for uniform object arrays.
        data = {"items": [{"id": i, "name": f"item{i}", "status": "active"} for i in range(1, 13)]}
        text = json.dumps(data)
        result = compress_json_toon(text, token_budget=1000)
        assert result.compression_ratio_pct > 50.0

    def test_non_uniform_json_falls_back_and_does_not_crash(self):
        data = {"customer": "John Smith", "details": {"nested": {"deep": "value"}}}
        text = json.dumps(data)
        result = compress_json_toon(text, token_budget=1000)
        # Should not contain TOON-specific syntax since it fell back.
        assert "[12]" not in result.compressed_text

    def test_plain_string_array_falls_back_not_toon(self):
        data = {"tags": ["a", "b", "c", "d"]}
        text = json.dumps(data)
        result = compress_json_toon(text, token_budget=1000)
        # Falls back to the minify+truncate path since it's not a
        # uniform OBJECT array (plain strings, not dicts).
        parsed_back = json.loads(result.compressed_text)
        assert parsed_back == data

    def test_invalid_json_returns_original_unchanged(self):
        text = "not valid json { at all"
        result = compress_json_toon(text, token_budget=100)
        assert result.compressed_text == text

    def test_toon_output_exceeding_budget_falls_back_to_truncation(self):
        # Even TOON-eligible data should respect token_budget -- if
        # TOON's own output is still too large, fall back rather than
        # silently overshooting the caller's budget.
        data = {"items": [{"id": i, "name": f"item{i}", "status": "active"} for i in range(1, 13)]}
        text = json.dumps(data)
        result = compress_json_toon(text, token_budget=10)
        # Should have truncation marker (fallback path), not raw TOON.
        parsed_back = json.loads(result.compressed_text)
        assert any(
            isinstance(v, str) and "more items" in v
            for v in parsed_back.get("items", [])
            if isinstance(v, str)
        )

    def test_original_tokens_reflects_input_size(self):
        data = {"items": [{"id": 1, "name": "a"}]}
        text = json.dumps(data)
        result = compress_json_toon(text, token_budget=1000)
        assert result.original_tokens == max(len(text) // 4, 1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])