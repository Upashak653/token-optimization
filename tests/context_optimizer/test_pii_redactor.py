"""
Unit tests for token_optimizer.context_optimizer.pii_redactor.

Uses the REAL Presidio library (not mocked), since the whole point is
verifying actual PII detection behavior. Skips gracefully if
presidio-analyzer isn't installed.

Tests specifically cover the two real problems found and fixed vs. an
earlier draft of this module:
  1. The earlier draft used a module-level singleton
     (`pii_redactor = ReversiblePIIRedactor()`) that loaded Presidio's
     AnalyzerEngine (and the spaCy model underneath it) at IMPORT time,
     breaking the lazy-load contract every other model-backed module in
     this project follows. Fixed: model loads only on first .redact()
     call.
  2. The earlier draft returned the raw token->original-PII mapping
     directly to the caller, which would round-trip real PII through
     API responses, logs, and telemetry. Fixed: mapping is stored
     server-side under a generated redaction_id (same pattern as
     reversible_compressor.py), never returned directly.
"""
import pytest

try:
    import presidio_analyzer  # noqa: F401

    _PRESIDIO_AVAILABLE = True
except ImportError:
    _PRESIDIO_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _PRESIDIO_AVAILABLE, reason="presidio-analyzer not installed"
)

from token_optimizer.context_optimizer.pii_redactor import (
    InMemoryMappingStore,
    PIIRedactor,
    RedactionResult,
)


class TestLazyLoading:
    def test_construction_does_not_load_analyzer(self):
        redactor = PIIRedactor()
        assert redactor._analyzer is None

    def test_analyzer_loads_only_after_first_redact_call(self):
        redactor = PIIRedactor()
        redactor.redact("My name is Jane Doe.")
        assert redactor._analyzer is not None


class TestRedact:
    @classmethod
    def setup_class(cls):
        # Shared across all tests in this class -- constructing a fresh
        # PIIRedactor per test method would trigger a fresh, full
        # Presidio/spaCy model load per test (each instance lazy-loads
        # its OWN AnalyzerEngine), which is exactly what caused this
        # test file to be OOM-killed the first time it ran with
        # per-method instances. This mirrors how the real API should
        # also use ONE shared instance (in _state, loaded once at
        # startup), not one created fresh per request.
        cls.redactor = PIIRedactor()

    def test_detects_person_name(self):
        result = self.redactor.redact("My name is John Smith.")
        assert "<PERSON_1>" in result.redacted_text
        assert "John Smith" not in result.redacted_text

    def test_detects_email_address(self):
        result = self.redactor.redact("Contact me at john@example.com.")
        assert "<EMAIL_ADDRESS_1>" in result.redacted_text
        assert "john@example.com" not in result.redacted_text

    def test_detects_phone_number(self):
        result = self.redactor.redact("Call me at 555-123-4567.")
        assert "<PHONE_NUMBER_1>" in result.redacted_text

    def test_detects_multiple_entities_in_one_text(self):
        text = "My name is John Smith and my email is john@example.com."
        result = self.redactor.redact(text)
        assert "<PERSON_1>" in result.redacted_text
        assert "<EMAIL_ADDRESS_1>" in result.redacted_text

    def test_text_with_no_pii_is_unchanged(self):
        text = "The weather today is sunny and pleasant."
        result = self.redactor.redact(text)
        assert result.redacted_text == text

    def test_returns_redaction_result_instance(self):
        result = self.redactor.redact("My name is Jane Doe.")
        assert isinstance(result, RedactionResult)

    def test_each_redaction_gets_a_unique_id(self):
        r1 = self.redactor.redact("My name is Alice.")
        r2 = self.redactor.redact("My name is Bob.")
        assert r1.redaction_id != r2.redaction_id

    def test_entity_counts_reflect_detections(self):
        text = "My name is John Smith and my email is john@example.com."
        result = self.redactor.redact(text)
        assert result.entity_counts.get("PERSON", 0) >= 1
        assert result.entity_counts.get("EMAIL_ADDRESS", 0) >= 1

    def test_mapping_is_not_directly_returned_to_caller(self):
        # The RedactionResult dataclass should NOT expose the raw
        # mapping -- confirms the fix for the "returns raw PII" issue.
        result = self.redactor.redact("My name is John Smith.")
        assert not hasattr(result, "mapping")


class TestRestore:
    @classmethod
    def setup_class(cls):
        cls.redactor = PIIRedactor()

    def test_restores_original_value_from_token(self):
        result = self.redactor.redact("My name is John Smith.")
        # Simulate an LLM echoing the token back in its own response.
        llm_response = "Hello <PERSON_1>, thanks for reaching out."
        restored = self.redactor.restore(llm_response, result.redaction_id)
        assert "John Smith" in restored
        assert "<PERSON_1>" not in restored

    def test_restores_multiple_tokens_correctly(self):
        text = "My name is John Smith and my email is john@example.com."
        result = self.redactor.redact(text)
        llm_response = result.redacted_text  # just echo the whole thing back
        restored = self.redactor.restore(llm_response, result.redaction_id)
        assert "John Smith" in restored
        assert "john@example.com" in restored

    def test_unknown_redaction_id_returns_none(self):
        result = self.redactor.restore("some text", "nonexistent-id")
        assert result is None

    def test_longer_tokens_do_not_get_partially_matched(self):
        # Regression-style check for the documented ordering concern:
        # replacing longest-token-first prevents <PERSON_1> from
        # partially matching inside <PERSON_10> during substring
        # replacement.
        store = InMemoryMappingStore()
        store.put("test-id", {"<PERSON_1>": "Alice", "<PERSON_10>": "Bob"})
        redactor = PIIRedactor(store=store)
        text = "Hello <PERSON_10> and <PERSON_1>."
        restored = redactor.restore(text, "test-id")
        assert restored == "Hello Bob and Alice."


class TestInMemoryMappingStore:
    def test_put_then_get_returns_stored_mapping(self):
        store = InMemoryMappingStore()
        store.put("id1", {"<PERSON_1>": "Alice"})
        assert store.get("id1") == {"<PERSON_1>": "Alice"}

    def test_get_unknown_id_returns_none(self):
        store = InMemoryMappingStore()
        assert store.get("nonexistent") is None

    def test_custom_store_is_used_by_redactor(self):
        custom_store = InMemoryMappingStore()
        redactor = PIIRedactor(store=custom_store)
        result = redactor.redact("My name is John Smith.")
        assert custom_store.get(result.redaction_id) is not None


class TestCustomConfiguration:
    def test_custom_entity_list_is_respected(self):
        redactor = PIIRedactor(entities=["PERSON"])
        text = "My name is John Smith and my email is john@example.com."
        result = redactor.redact(text)
        assert "<PERSON_1>" in result.redacted_text
        # EMAIL_ADDRESS not in the requested entity list, should survive.
        assert "john@example.com" in result.redacted_text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])