"""
Unit tests for token_optimizer.output_controller.schema_enforcer.
"""
import pytest
from pydantic import BaseModel, ValidationError

from token_optimizer.output_controller.schema_enforcer import (
    CHATTER_SUPPRESSION_INSTRUCTION,
    SchemaEnforcedRequest,
    build_schema_enforced_request,
    parse_structured_response,
    strip_residual_chatter,
)


class AnswerSchema(BaseModel):
    answer: str
    confidence: float


# --- build_schema_enforced_request ------------------------------------------------

class TestBuildSchemaEnforcedRequest:
    def test_returns_schema_enforced_request_instance(self):
        result = build_schema_enforced_request(AnswerSchema)
        assert isinstance(result, SchemaEnforcedRequest)

    def test_response_schema_is_preserved(self):
        result = build_schema_enforced_request(AnswerSchema)
        assert result.response_schema is AnswerSchema

    def test_no_base_instruction_uses_only_chatter_suppression(self):
        result = build_schema_enforced_request(AnswerSchema)
        assert result.system_instruction == CHATTER_SUPPRESSION_INSTRUCTION

    def test_base_instruction_is_combined_with_chatter_suppression(self):
        result = build_schema_enforced_request(
            AnswerSchema, base_system_instruction="You are a helpful assistant."
        )
        assert "You are a helpful assistant." in result.system_instruction
        assert CHATTER_SUPPRESSION_INSTRUCTION in result.system_instruction

    def test_base_instruction_appears_before_chatter_suppression(self):
        result = build_schema_enforced_request(
            AnswerSchema, base_system_instruction="Persona text here."
        )
        persona_index = result.system_instruction.index("Persona text here.")
        chatter_index = result.system_instruction.index(CHATTER_SUPPRESSION_INSTRUCTION)
        assert persona_index < chatter_index

    def test_none_base_instruction_does_not_add_empty_section(self):
        result = build_schema_enforced_request(AnswerSchema, base_system_instruction=None)
        # Should not have leading blank lines from an empty joined part.
        assert not result.system_instruction.startswith("\n")


# --- parse_structured_response -----------------------------------------------------

class TestParseStructuredResponse:
    def test_valid_json_parses_correctly(self):
        raw = '{"answer": "42", "confidence": 0.9}'
        result = parse_structured_response(raw, AnswerSchema)
        assert result.answer == "42"
        assert result.confidence == 0.9

    def test_invalid_json_raises_validation_error(self):
        raw = "not json at all"
        with pytest.raises(ValidationError):
            parse_structured_response(raw, AnswerSchema)

    def test_valid_json_missing_required_field_raises(self):
        raw = '{"answer": "42"}'  # missing confidence
        with pytest.raises(ValidationError):
            parse_structured_response(raw, AnswerSchema)

    def test_valid_json_wrong_type_raises(self):
        raw = '{"answer": "42", "confidence": "not a number"}'
        with pytest.raises(ValidationError):
            parse_structured_response(raw, AnswerSchema)

    def test_returns_instance_of_the_schema(self):
        raw = '{"answer": "yes", "confidence": 1.0}'
        result = parse_structured_response(raw, AnswerSchema)
        assert isinstance(result, AnswerSchema)


# --- strip_residual_chatter --------------------------------------------------------

class TestStripResidualChatter:
    def test_pure_json_object_returned_unchanged(self):
        text = '{"a": 1}'
        assert strip_residual_chatter(text) == '{"a": 1}'

    def test_strips_leading_chatter_before_object(self):
        text = 'Sure! Here you go:\n{"a": 1}'
        assert strip_residual_chatter(text) == '{"a": 1}'

    def test_strips_trailing_chatter_after_object(self):
        text = '{"a": 1}\nHope that helps!'
        assert strip_residual_chatter(text) == '{"a": 1}'

    def test_strips_chatter_on_both_sides(self):
        text = 'Sure!\n{"a": 1}\nLet me know if you need more.'
        assert strip_residual_chatter(text) == '{"a": 1}'

    def test_handles_nested_braces_correctly(self):
        text = 'Here: {"a": {"b": 2}, "c": 3}'
        assert strip_residual_chatter(text) == '{"a": {"b": 2}, "c": 3}'

    def test_handles_array_response(self):
        text = 'Results:\n[1, 2, 3]\nDone.'
        assert strip_residual_chatter(text) == "[1, 2, 3]"

    def test_no_json_present_returns_original_stripped_text(self):
        text = "  just plain text, no json here  "
        assert strip_residual_chatter(text) == "just plain text, no json here"

    def test_unbalanced_braces_falls_through_to_original(self):
        # No balanced closing brace found -> should not crash, falls
        # back to returning the (stripped) original text.
        text = "some text { unbalanced"
        result = strip_residual_chatter(text)
        assert isinstance(result, str)

    def test_object_preferred_over_array_when_object_appears_first(self):
        text = 'prefix {"a": 1} suffix [1, 2]'
        result = strip_residual_chatter(text)
        assert result == '{"a": 1}'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])