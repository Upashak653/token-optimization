"""
Unit tests for token_optimizer.context_optimizer.structural_metadata_detector.

Deliberately tests against TWO different domains (SAP-style
functional-spec text, and synthetic GenAI/ML-style metadata) to prove
this detector generalizes structurally rather than being keyword-tied
to one document template -- the explicit goal that motivated building
this module instead of extending the earlier template-specific keyword
lists in importance_scorer.py.

Two real bugs were found and fixed while building this module:

1. The original density/short-line signals correctly generalized to
   single short labels (e.g. "Status: Draft") but REGRESSED on a real
   ACME line that concatenates multiple metadata fields into one
   24-word run-on sentence with terminal punctuation ("Version V.01 ...
   Document status: Under Review. CR Owner: Sam."). Fixed by adding a
   key:value COUNT signal (>=2 matches) alongside the density signal,
   since density alone (0.23) narrowly missed the 0.3 threshold on this
   multi-field case.

2. The verb-detection fallback (used when spaCy isn't available)
   originally matched bare "-s"/"-es" suffixes as a verb signal, which
   is far too broad -- it matches ordinary PLURAL NOUNS ("functions",
   "characteristics", "fields") constantly, causing false "has a verb"
   results on genuine titles/labels. Narrowed to "-ed"/"-ing" plus an
   explicit auxiliary/common-verb list.
"""
import pytest

from token_optimizer.context_optimizer.structural_metadata_detector import (
    StructuralMetadataSignals,
    analyze_structural_metadata,
)

# Synthetic text modeled on a SAP functional specification.
SAP_MULTI_FIELD_METADATA = (
    "Version V.01 - Region Derivation for Sales Channel (SBX) and Sales "
    "Person, dated 06/03/2026, authored by Alex. Document status: "
    "Under Review. CR Owner: Sam."
)
SAP_BRACKET_TITLE = (
    "< X.YY.01.02.03 -  Region Derivation for Sales Channel(SBX) and Sales Person>"
)
SAP_BUSINESS_CONTENT = (
    "There is no SAP standard solution to derive partner function value "
    "SU - SBX in the characteristic ZZ003 and Sales person ZZ005 while "
    "creating the sales order due to Sales order maintains with "
    "multiple partner functions."
)
SAP_DERIVATION_LOGIC = (
    "Two user defined characteristics are created and activated in "
    "Operating concern characteristic structure: ZZ003 - Partner Function."
)

SAP_DERIVATION_LOGIC_FULL = (
    "Two user defined characteristics are created and activated in "
    "Operating concern characteristic structure: ZZ003 - Partner "
    "Function. New derivation rule created with enhancement. Logic to "
    "derive values: Pick the values from COPA-KAUFN and pass the same "
    "to VBPA-VBELN and VBPA-PARVW = SU. Pick the values from "
    "VBPA-PARVW = SU and VBPA-KUNNR and update target fields: "
    "VBPA-PARVW to COPA-ZZ003, VBPA-KUNNR to COPA-ZZ005."
)

# Synthetic GenAI/ML-domain content -- never seen during the original
# template-specific fix, used here specifically to test generalization.
GENAI_KEY_VALUE_LINE = "Model: gpt-4-turbo, License: MIT, Version: 2.1.0, Author: OpenAI Research Team"
GENAI_SHORT_LABEL = "Status: Draft"
GENAI_MARKDOWN_HEADER = "# Introduction"
GENAI_TITLE_LINE = "Model Card for LLaMA-3-70B"
GENAI_CONTENT_1 = (
    "The model was trained using reinforcement learning from human "
    "feedback to improve alignment with user intent and reduce harmful "
    "outputs."
)
GENAI_CONTENT_2 = (
    "Fine-tuning on domain-specific data significantly improved "
    "accuracy on the benchmark, raising scores from 62% to 81% across "
    "all tested categories."
)


class TestGeneralizationAcrossSapDomain:
    def test_multi_field_metadata_line_is_detected(self):
        result = analyze_structural_metadata(SAP_MULTI_FIELD_METADATA)
        assert result.is_likely_metadata is True

    def test_bracket_title_line_is_detected(self):
        result = analyze_structural_metadata(SAP_BRACKET_TITLE)
        assert result.is_likely_metadata is True

    def test_real_business_content_is_not_flagged(self):
        result = analyze_structural_metadata(SAP_BUSINESS_CONTENT)
        assert result.is_likely_metadata is False

    def test_real_derivation_logic_is_not_flagged(self):
        result = analyze_structural_metadata(SAP_DERIVATION_LOGIC)
        assert result.is_likely_metadata is False


class TestGeneralizationAcrossGenaiDomain:
    """Proves the detector works on a domain it was never tuned against
    -- the whole point of building a structural detector instead of
    extending the template-specific keyword lists."""

    def test_key_value_metadata_line_is_detected(self):
        result = analyze_structural_metadata(GENAI_KEY_VALUE_LINE)
        assert result.is_likely_metadata is True
        assert result.key_value_density > 0.5

    def test_short_label_is_detected(self):
        result = analyze_structural_metadata(GENAI_SHORT_LABEL)
        assert result.is_likely_metadata is True

    def test_markdown_header_is_detected(self):
        result = analyze_structural_metadata(GENAI_MARKDOWN_HEADER)
        assert result.is_likely_metadata is True

    def test_title_line_is_detected(self):
        result = analyze_structural_metadata(GENAI_TITLE_LINE)
        assert result.is_likely_metadata is True

    def test_real_ml_content_sentence_1_is_not_flagged(self):
        result = analyze_structural_metadata(GENAI_CONTENT_1)
        assert result.is_likely_metadata is False

    def test_real_ml_content_sentence_2_is_not_flagged(self):
        result = analyze_structural_metadata(GENAI_CONTENT_2)
        assert result.is_likely_metadata is False


class TestKeyValueCountSignal:
    """Regression tests for bug 1: multi-field metadata written as a
    run-on sentence must still be caught via the COUNT signal, not just
    density, since density alone can narrowly miss the threshold."""

    def test_two_or_more_key_value_pairs_triggers_metadata_regardless_of_density(self):
        # Deliberately long surrounding text to keep density low while
        # still having 2+ distinct key:value pairs.
        text = (
            "This document was prepared over several long working "
            "sessions with the extended review team. Status: Draft. "
            "Owner: Priya."
        )
        result = analyze_structural_metadata(text, min_key_value_matches=2)
        assert result.is_likely_metadata is True

    def test_single_key_value_pair_alone_does_not_trigger_count_signal(self):
        text = (
            "This document was prepared over several long working "
            "sessions with the extended review team. Status: Draft."
        )
        result = analyze_structural_metadata(text, min_key_value_matches=2)
        # Only one match -- count signal shouldn't fire; density alone
        # on this long sentence should also stay low.
        assert result.key_value_density < 0.3

    def test_real_technical_content_with_colons_is_not_falsely_flagged(self):
        # CRITICAL regression test: this exact real chunk (the single
        # highest-relevance chunk in a real production test, rerank
        # score 0.96) was WRONGLY excluded by an earlier version of this
        # detector. Its explanatory colons ("...structure: ZZ003...",
        # "Logic to derive values: Pick the values from...", "...target
        # fields: VBPA-PARVW to COPA-ZZ003...") landed at almost the
        # IDENTICAL raw density (0.228) as genuine ACME metadata (0.230)
        # -- density alone could not tell them apart. Fixed by requiring
        # the matched "value" after each colon to be SHORT and properly
        # terminated (comma/period/end), not a continuing clause/sentence.
        # This test must never regress: excluding this chunk means
        # excluding the actual answer to the user's question.
        text = SAP_DERIVATION_LOGIC_FULL
        result = analyze_structural_metadata(text)
        assert result.is_likely_metadata is False, (
            "REGRESSION: real technical content with explanatory colons "
            "was wrongly classified as metadata -- this would silently "
            "drop the most important chunk in a real pipeline run."
        )


class TestVerbDetectionFallback:
    """Regression tests for bug 2: the crude fallback must not treat
    ordinary plural nouns as verbs."""

    def test_plural_noun_heavy_title_is_not_falsely_verb_detected(self):
        # "Functions" and "Characteristics" are plural nouns, not verbs
        # -- a naive "-s" suffix match would incorrectly flag this as
        # having a verb, causing it to be missed as a title.
        text = "Partner Functions and Sales Characteristics Overview"
        result = analyze_structural_metadata(text)
        assert result.has_low_verb_density is True

    def test_real_verb_is_still_detected(self):
        text = "The system requires additional configuration before use."
        result = analyze_structural_metadata(text)
        assert result.has_low_verb_density is False

    def test_ing_form_verb_is_detected(self):
        text = "The team is testing the new configuration thoroughly."
        result = analyze_structural_metadata(text)
        assert result.has_low_verb_density is False

    def test_ed_form_verb_is_detected(self):
        text = "The report was generated automatically overnight."
        result = analyze_structural_metadata(text)
        assert result.has_low_verb_density is False


class TestEdgeCases:
    def test_empty_string_is_treated_as_metadata(self):
        result = analyze_structural_metadata("")
        assert result.is_likely_metadata is True

    def test_returns_structural_metadata_signals_instance(self):
        result = analyze_structural_metadata("Status: Draft")
        assert isinstance(result, StructuralMetadataSignals)

    def test_long_substantive_paragraph_is_never_flagged_regardless_of_punctuation(self):
        # A long, real paragraph without terminal punctuation shouldn't
        # be misclassified just because it's technically "unpunctuated"
        # -- the >25-word guard in verb detection plus lack of kv
        # structure should keep this correctly classified as content.
        text = (
            "the system processes incoming sales orders and validates "
            "each partner function against the customer master data "
            "before updating the profitability segment with the derived "
            "characteristics for downstream reporting purposes across "
            "all relevant company codes and plants"
        )
        result = analyze_structural_metadata(text)
        assert result.is_likely_metadata is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])