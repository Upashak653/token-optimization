"""
Unit tests for token_optimizer.context_optimizer.fact_preservation_checker.

Built as a deterministic, no-LLM-call alternative for catching the exact
blind spot documented in compression_fidelity.py: embedding similarity
cannot distinguish "$52,000" from "$25,000" if the surrounding sentence
structure is unchanged. This module catches that class of error by
directly extracting and verifying hard facts (currency, percentages,
dates, numeric IDs) rather than comparing overall meaning-shape.
"""
import pytest

from token_optimizer.context_optimizer.fact_preservation_checker import (
    ExtractedFact,
    FactPreservationResult,
    check_fact_preservation,
    extract_facts,
)


# --- extract_facts -----------------------------------------------------------

class TestExtractFactsCurrency:
    def test_extracts_dollar_amount(self):
        facts = extract_facts("The refund was $52,000.")
        assert any(f.fact_type == "currency" and f.value == "$52,000" for f in facts)

    def test_extracts_dollar_amount_with_decimal(self):
        facts = extract_facts("The price is $19.99.")
        assert any(f.fact_type == "currency" and f.value == "$19.99" for f in facts)

    def test_currency_not_double_counted_as_bare_number(self):
        facts = extract_facts("The refund was $52,000.")
        bare_number_matches = [f for f in facts if f.fact_type == "bare_number"]
        assert not any("52,000" in f.value for f in bare_number_matches)


class TestExtractFactsPercentage:
    def test_extracts_percentage(self):
        facts = extract_facts("Accuracy improved by 15%.")
        assert any(f.fact_type == "percentage" for f in facts)


class TestExtractFactsDates:
    def test_extracts_slash_date(self):
        facts = extract_facts("The document is dated 06/03/2026.")
        assert any(f.fact_type == "date_slash" and f.value == "06/03/2026" for f in facts)

    def test_extracts_written_date(self):
        facts = extract_facts("Approved on 21 Aug 2026.")
        assert any(f.fact_type == "date_written" and f.value == "21 Aug 2026" for f in facts)


class TestExtractFactsBareNumbers:
    def test_extracts_multi_digit_bare_number(self):
        facts = extract_facts("Account ID: 839291.")
        assert any(f.fact_type == "bare_number" and f.value == "839291" for f in facts)

    def test_single_digit_numbers_are_ignored(self):
        # Single digits are too common/noisy to be meaningful "facts"
        # worth checking (e.g. "step 3" isn't the kind of drift this
        # module is meant to catch).
        facts = extract_facts("This is step 3 of the process.")
        assert not any(f.value == "3" for f in facts)

    def test_no_facts_in_plain_prose(self):
        facts = extract_facts("The team met to discuss the quarterly plan.")
        assert facts == []


# --- check_fact_preservation: the core motivating case -----------------------

class TestCatchesAlteredNumbers:
    """The exact blind spot this module exists to close."""

    def test_altered_currency_amount_is_caught(self):
        original = "The refund was approved for $52,000 on 21 Aug 2026."
        altered = "The refund was approved for $25,000 on 21 Aug 2026."
        result = check_fact_preservation(original, altered)
        assert result.is_fully_preserved is False
        assert any(f.value == "$52,000" for f in result.missing_facts)

    def test_preservation_rate_reflects_partial_loss(self):
        original = "The refund was approved for $52,000 on 21 Aug 2026."
        altered = "The refund was approved for $25,000 on 21 Aug 2026."
        result = check_fact_preservation(original, altered)
        # 1 of 2 facts survived (date did, amount didn't)
        assert result.preservation_rate == pytest.approx(0.5)


class TestCorrectCompressionPassesCleanly:
    def test_shortened_but_accurate_text_is_fully_preserved(self):
        original = "The refund was approved for $52,000 on 21 Aug 2026."
        compressed = "Refund approved: $52,000, 21 Aug 2026."
        result = check_fact_preservation(original, compressed)
        assert result.is_fully_preserved is True
        assert result.preservation_rate == 1.0

    def test_heavily_reworded_but_fact_preserving_text_still_passes(self):
        # Even LLMLingua-style fragment output should pass, since the
        # exact substring just needs to appear anywhere.
        original = "Payment amount was $52,000 on 18 Aug 2026."
        fragmented = "Payment $52,000 18 Aug 2026"
        result = check_fact_preservation(original, fragmented)
        assert result.is_fully_preserved is True


class TestDroppedFacts:
    def test_fact_dropped_entirely_is_caught(self):
        original = "The refund was approved for $52,000 on 21 Aug 2026."
        dropped = "The refund was approved."
        result = check_fact_preservation(original, dropped)
        assert result.is_fully_preserved is False
        assert len(result.missing_facts) == 2

    def test_all_facts_dropped_gives_zero_preservation_rate(self):
        original = "Payment of $52,000 was made on 21 Aug 2026."
        no_facts = "A payment was made."
        result = check_fact_preservation(original, no_facts)
        assert result.preservation_rate == 0.0


class TestEdgeCases:
    def test_original_with_no_facts_gives_perfect_preservation(self):
        # Nothing to lose -- trivially "fully preserved".
        original = "The team discussed the plan."
        compressed = "Team discussed plan."
        result = check_fact_preservation(original, compressed)
        assert result.is_fully_preserved is True
        assert result.preservation_rate == 1.0
        assert result.total_facts == 0

    def test_duplicate_facts_in_original_are_deduplicated(self):
        original = "The amount was $52,000. Confirmed: $52,000 total."
        compressed = "Amount confirmed: $52,000."
        result = check_fact_preservation(original, compressed)
        assert result.total_facts == 1  # deduplicated, not counted twice
        assert result.is_fully_preserved is True

    def test_returns_fact_preservation_result_instance(self):
        result = check_fact_preservation("The amount was $52,000.", "$52,000.")
        assert isinstance(result, FactPreservationResult)

    def test_extract_facts_returns_extracted_fact_instances(self):
        facts = extract_facts("The amount was $52,000.")
        assert all(isinstance(f, ExtractedFact) for f in facts)


class TestSapStyleContent:
    def test_sap_field_codes_with_version_and_date_preserved(self):
        original = (
            "Two user defined characteristics ZZ003 and ZZ005 were "
            "created. Version V.01, dated 06/03/2026."
        )
        compressed = "ZZ003 ZZ005 characteristics created V.01 06/03/2026"
        result = check_fact_preservation(original, compressed)
        assert result.is_fully_preserved is True

    def test_real_document_metadata_altered_date_is_caught(self):
        original = "Document status: Under Review. Dated 06/03/2026."
        altered_date = "Document status: Under Review. Dated 06/04/2026."
        result = check_fact_preservation(original, altered_date)
        assert result.is_fully_preserved is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])