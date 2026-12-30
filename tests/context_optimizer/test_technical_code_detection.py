"""
Tests for the technical-code entity detection fix to
importance_scorer.score_named_entities.

Real bug found via manual pipeline testing on SAP-style data: the
sentence containing the actual field-mapping logic ("Logic to derive
values: Pick the values from COPA-KAUFN and pass the same to
VBPA-VBELN...") scored LOWER than a neighboring setup sentence, purely
because SAP table-field codes (COPA-KAUFN, VBPA-VBELN, VBPA-PARVW,
ZZ003, COPA-ZZ003, VBPA-KUNNR, COPA-ZZ005) are ALL-CAPS/hyphenated
identifiers that never match the original named-entity regex
(`[A-Z][a-z]+`, which requires a capital followed by lowercase letters
-- "Alex" matches, "COPA-KAUFN" does not). This silently buried the
single most technically important sentence in the whole real document
under a setup sentence that only won on incidental position + a couple
of Title-Case words.

The fix folds technical-code detection into score_named_entities (not a
new top-level signal) on the theory that a specific system identifier
IS conceptually a named entity -- a specific, individually-identifiable
reference worth preserving -- just enterprise-flavored rather than
person/place-flavored. This avoids touching the Pydantic
SignalBreakdown schema in importance_models.py.

Generalization: tested against non-SAP technical codes too (HTTP error
codes, JIRA tickets, SKU numbers, model names) to confirm this isn't a
SAP-specific patch, matching the same domain-independence discipline
used for the earlier structural_metadata_detector fix.
"""
import pytest

from token_optimizer.context_optimizer.importance_scorer import (
    ImportanceScorer,
    score_named_entities,
)

# Synthetic text modeled on a SAP functional specification.
REAL_SETUP_SENTENCE = (
    "Two user defined characteristics are created and activated in "
    "Operating concern characteristic structure: ZZ003 - Partner Function."
)
REAL_FIELD_MAPPING_SENTENCE_1 = (
    "Logic to derive values: Pick the values from COPA-KAUFN and pass "
    "the same to VBPA-VBELN and VBPA-PARVW = SU."
)
REAL_FIELD_MAPPING_SENTENCE_2 = (
    "Pick the values from VBPA-PARVW = SU and VBPA-KUNNR and update "
    "target fields: VBPA-PARVW to COPA-ZZ003, VBPA-KUNNR to COPA-ZZ005."
)


class TestTechnicalCodeDetection:
    def test_hyphenated_sap_field_code_is_detected(self):
        assert score_named_entities("The value is stored in COPA-KAUFN.") > 0.0

    def test_multiple_hyphenated_codes_detected(self):
        text = "Map VBPA-VBELN to COPA-ZZ003 and VBPA-KUNNR to COPA-ZZ005."
        assert score_named_entities(text) > 0.0

    def test_caps_plus_digits_code_is_detected(self):
        assert score_named_entities("Set the characteristic ZZ003 accordingly.") > 0.0

    def test_bare_short_acronym_alone_does_not_over_trigger(self):
        # "SU" alone (2 letters, no hyphen/digit) shouldn't be treated
        # as a strong technical-code signal on its own -- too generic,
        # would create noise (many two-letter abbreviations exist that
        # aren't meaningfully "codes").
        text = "Set the partner function value to SU only."
        # Should not score at ceiling purely from "SU" -- some score is
        # fine if a real proper noun elsewhere contributes, but "SU"
        # itself must not match the technical-code pattern.
        from token_optimizer.context_optimizer.importance_scorer import _TECH_CODE_RE
        assert not _TECH_CODE_RE.search("SU")

    def test_bare_common_acronym_does_not_match_as_technical_code(self):
        from token_optimizer.context_optimizer.importance_scorer import _TECH_CODE_RE
        assert not _TECH_CODE_RE.search("SAP")
        assert not _TECH_CODE_RE.search("CEO")
        assert not _TECH_CODE_RE.search("USA")


class TestRealFailingSentencePair:
    """The exact data-driven regression this fix addresses."""

    def test_field_mapping_sentence_1_now_scores_above_zero_on_named_entity(self):
        # Before the fix, this scored named_entity=0.0 despite containing
        # three real SAP field codes (COPA-KAUFN, VBPA-VBELN, VBPA-PARVW).
        assert score_named_entities(REAL_FIELD_MAPPING_SENTENCE_1) > 0.0

    def test_field_mapping_sentence_2_now_scores_above_zero_on_named_entity(self):
        assert score_named_entities(REAL_FIELD_MAPPING_SENTENCE_2) > 0.0

    def test_field_mapping_sentences_are_no_longer_buried(self):
        # Full ImportanceScorer combination check: the field-mapping
        # sentences must now score competitively against the setup
        # sentence, not systematically near-zero. Exact tie-breaking
        # still depends on position bonus (unaffected by this fix,
        # a separate signal) -- the point is these sentences are no
        # longer buried at ~1/3 the setup sentence's score.
        scorer = ImportanceScorer()
        setup_score = scorer.score(REAL_SETUP_SENTENCE, index=0, total=4).score
        mapping_score = scorer.score(REAL_FIELD_MAPPING_SENTENCE_1, index=2, total=4).score

        # Before the fix: setup=0.300, mapping=0.100 (3x gap).
        # After the fix: gap should be meaningfully smaller.
        assert mapping_score >= setup_score * 0.5, (
            "REGRESSION: field-mapping sentence with real SAP codes is "
            "still being scored far below a generic setup sentence -- "
            "the technical-code detection fix isn't taking effect."
        )


class TestGeneralizationBeyondSap:
    """Proves this isn't a SAP-specific patch -- same discipline as the
    structural_metadata_detector's cross-domain testing."""

    def test_http_error_code_detected(self):
        text = "The request failed with error code HTTP-404 during testing."
        assert score_named_entities(text) > 0.0

    def test_jira_ticket_reference_detected(self):
        text = "Please see ticket JIRA-1523 for the full requirements."
        assert score_named_entities(text) > 0.0

    def test_sku_product_code_detected(self):
        text = "The item with part number SKU-88213 was out of stock."
        assert score_named_entities(text) > 0.0

    def test_model_name_code_detected(self):
        text = "Model GPT-4 was used for this evaluation round."
        assert score_named_entities(text) > 0.0

    def test_plain_prose_without_codes_unaffected(self):
        text = "The team met yesterday to discuss the quarterly results."
        # Should still correctly detect "The team" isn't a proper noun
        # (sentence-initial) and no technical codes exist here.
        assert score_named_entities(text) == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])