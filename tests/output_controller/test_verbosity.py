"""
Unit tests for token_optimizer.output_controller.verbosity_classifier.

Includes regression tests for two Optional-detection bugs found and
fixed while writing these tests: has_nested_models and has_list_fields
both originally missed Optional[NestedModel] / Optional[list[...]]
fields, since typing.Union[...] is not itself a `type` instance.
"""
from typing import List, Optional

import pytest
from pydantic import BaseModel

from token_optimizer.output_controller.verbosity_classifier import (
    VerbosityLevel,
    _analyze_schema_complexity,
    adaptive_output_ceiling,
    classify_verbosity,
    schema_based_output_ceiling,
)


# --- classify_verbosity --------------------------------------------------------

class TestClassifyVerbosity:
    def test_explain_query_is_verbose(self):
        assert classify_verbosity("Explain how photosynthesis works") == VerbosityLevel.VERBOSE

    def test_why_query_is_verbose(self):
        assert classify_verbosity("Why does this happen?") == VerbosityLevel.VERBOSE

    def test_classify_query_is_terse(self):
        assert classify_verbosity("Classify this ticket") == VerbosityLevel.TERSE

    def test_extract_query_is_terse(self):
        assert classify_verbosity("Extract the invoice number") == VerbosityLevel.TERSE

    def test_neutral_query_is_moderate(self):
        assert classify_verbosity("List the open tickets") == VerbosityLevel.MODERATE

    def test_empty_string_is_moderate(self):
        assert classify_verbosity("") == VerbosityLevel.MODERATE

    def test_is_case_insensitive(self):
        assert classify_verbosity("EXPLAIN how this works") == VerbosityLevel.VERBOSE

    def test_terse_signal_wins_when_more_terse_hits_than_verbose(self):
        # "what is" (terse) + no verbose hits -> terse
        assert classify_verbosity("What is the capital of France?") == VerbosityLevel.TERSE

    def test_verbose_wins_when_hits_are_equal_but_nonzero(self):
        # One verbose hit, one terse hit -> tie goes to verbose per the
        # source logic (elif verbose_hits > 0, checked after the strict
        # terse_hits > verbose_hits check fails on a tie).
        text = "What is this, and can you explain why it happens?"
        assert classify_verbosity(text) == VerbosityLevel.VERBOSE


# --- adaptive_output_ceiling ----------------------------------------------------

class TestAdaptiveOutputCeiling:
    def test_terse_query_gets_small_ceiling(self):
        assert adaptive_output_ceiling("Classify this") == 150

    def test_verbose_query_gets_large_ceiling(self):
        assert adaptive_output_ceiling("Explain in detail how this works") == 1500

    def test_moderate_query_gets_medium_ceiling(self):
        assert adaptive_output_ceiling("List the tickets") == 500


# --- _analyze_schema_complexity / schema_based_output_ceiling -------------------

class SimpleSchema(BaseModel):
    name: str
    age: int


class NestedInner(BaseModel):
    value: int


class NestedSchema(BaseModel):
    name: str
    detail: NestedInner


class ListSchema(BaseModel):
    name: str
    tags: List[str]


class OptionalNestedSchema(BaseModel):
    name: str
    detail: Optional[NestedInner] = None


class OptionalListSchema(BaseModel):
    name: str
    tags: Optional[List[str]] = None


class TestAnalyzeSchemaComplexity:
    def test_simple_schema_field_count(self):
        result = _analyze_schema_complexity(SimpleSchema)
        assert result.field_count == 2

    def test_simple_schema_has_no_nested_models(self):
        result = _analyze_schema_complexity(SimpleSchema)
        assert result.has_nested_models is False

    def test_simple_schema_has_no_list_fields(self):
        result = _analyze_schema_complexity(SimpleSchema)
        assert result.has_list_fields is False

    def test_directly_nested_model_detected(self):
        result = _analyze_schema_complexity(NestedSchema)
        assert result.has_nested_models is True

    def test_direct_list_field_detected(self):
        result = _analyze_schema_complexity(ListSchema)
        assert result.has_list_fields is True

    def test_optional_nested_model_detected(self):
        # Regression test: Optional[NestedInner] must be detected as
        # nested, not silently missed because Union isn't a `type`.
        result = _analyze_schema_complexity(OptionalNestedSchema)
        assert result.has_nested_models is True

    def test_optional_list_field_detected(self):
        # Regression test: same Optional-detection gap, for list fields.
        result = _analyze_schema_complexity(OptionalListSchema)
        assert result.has_list_fields is True

    def test_optional_nested_schema_does_not_falsely_flag_list(self):
        result = _analyze_schema_complexity(OptionalNestedSchema)
        assert result.has_list_fields is False


class TestSchemaBasedOutputCeiling:
    def test_simple_schema_uses_base_calculation(self):
        # 2 fields * 40 tokens/field = 80, but floored at 100
        ceiling = schema_based_output_ceiling(SimpleSchema)
        assert ceiling == 100

    def test_nested_schema_gets_multiplier(self):
        simple_ceiling = schema_based_output_ceiling(SimpleSchema)
        nested_ceiling = schema_based_output_ceiling(NestedSchema)
        assert nested_ceiling > simple_ceiling

    def test_list_schema_gets_larger_multiplier_than_nested(self):
        nested_ceiling = schema_based_output_ceiling(NestedSchema)
        list_ceiling = schema_based_output_ceiling(ListSchema)
        # list multiplier (2.0) > nested multiplier (1.5) in the source
        assert list_ceiling > nested_ceiling

    def test_custom_tokens_per_field_is_respected(self):
        default_ceiling = schema_based_output_ceiling(SimpleSchema, tokens_per_field=40)
        custom_ceiling = schema_based_output_ceiling(SimpleSchema, tokens_per_field=200)
        assert custom_ceiling > default_ceiling

    def test_never_goes_below_floor_of_100(self):
        # A schema with very few fields and no multipliers should still
        # floor at 100, never go lower.
        class TinySchema(BaseModel):
            x: int

        ceiling = schema_based_output_ceiling(TinySchema, tokens_per_field=1)
        assert ceiling == 100

    def test_optional_nested_schema_gets_nested_multiplier(self):
        # Regression: since has_nested_models now correctly detects
        # Optional[NestedInner], the ceiling should reflect that.
        plain_ceiling = schema_based_output_ceiling(SimpleSchema)
        optional_nested_ceiling = schema_based_output_ceiling(OptionalNestedSchema)
        assert optional_nested_ceiling > plain_ceiling


if __name__ == "__main__":
    pytest.main([__file__, "-v"])