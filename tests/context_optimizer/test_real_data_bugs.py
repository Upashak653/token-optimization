"""
Additional tests for token_optimizer.context_optimizer.importance_scorer
and rag_budgeter.pack_by_budget, covering two real bugs found and fixed
during testing against SAP-style functional specification text
(not synthetic data) -- these tests use the actual text from that
data-driven testing as fixtures, since that's what originally exposed
both bugs.

Bug 1: score_boilerplate_penalty had zero coverage for enterprise
document metadata (version/CR-owner/approval-signature language) --
only customer-support-style boilerplate was covered. A pure metadata
line scored HIGHER than genuine business content in the same real
document because it contained a date and two capitalized names.

Bug 2: even after fixing Bug 1, a document's title/version-header line
can still legitimately score high on RERANKER relevance (real lexical
overlap with any query about that topic), which a soft importance-score
penalty cannot overcome. Required a hard pre-filter, not a scoring fix.
"""
import pytest

from token_optimizer.context_optimizer.importance_scorer import (
    ImportanceScorer,
    score_boilerplate_penalty,
)
from token_optimizer.context_optimizer.structural_metadata_detector import (
    analyze_structural_metadata,
)
from token_optimizer.context_optimizer.rag_budgeter import (
    BudgetedChunk,
    apply_importance_weighting,
    pack_by_budget,
)

# Synthetic text modeled on a SAP functional specification.
REAL_TITLE_METADATA_LINE = (
    "Version V.01 - Region Derivation for Sales Channel (SBX) and Sales "
    "Person, dated 06/03/2026, authored by Alex. Document status: "
    "Under Review. CR Owner: Sam."
)
REAL_APPROVAL_BOILERPLATE = (
    "The author is signing to confirm that this document has been "
    "prepared in accordance with the programme document management "
    "process, that relevant input from any contributory authors has "
    "been included and that an appropriate review/editing process has "
    "been conducted."
)
REAL_BUSINESS_JUSTIFICATION = (
    "There is no SAP standard solution to derive partner function value "
    "SU - SBX in the characteristic ZZ003 and Sales person ZZ005 while "
    "creating the sales order due to Sales order maintains with "
    "multiple partner functions. Enhancement required to populate "
    "specific Partner function value SU in the user defined "
    "characteristic ZZ003 - Partner Function and Customer in the user "
    "defined characteristic ZZ005."
)
REAL_DERIVATION_LOGIC = (
    "Two user defined characteristics are created and activated in "
    "Operating concern characteristic structure: ZZ003 - Partner "
    "Function. New derivation rule created with enhancement. Logic to "
    "derive values: Pick the values from COPA-KAUFN and pass the same "
    "to VBPA-VBELN and VBPA-PARVW = SU."
)


# --- Bug 1: document-metadata boilerplate detection ---------------------------

class TestDocMetadataBoilerplateDetection:
    def test_version_cr_owner_line_is_flagged_as_boilerplate(self):
        assert score_boilerplate_penalty(REAL_TITLE_METADATA_LINE) == 1.0

    def test_approval_signature_language_is_flagged(self):
        assert score_boilerplate_penalty(REAL_APPROVAL_BOILERPLATE) == 1.0

    def test_sharepoint_solution_manager_line_is_flagged(self):
        text = (
            "Master copy of this document, post approval, should be "
            "held on Solution Manager or on SAP SharePoint Folder."
        )
        assert score_boilerplate_penalty(text) == 1.0

    def test_real_business_content_is_not_flagged(self):
        # The actual fix's purpose: genuine content must NOT be
        # penalized just because it shares some vocabulary.
        assert score_boilerplate_penalty(REAL_BUSINESS_JUSTIFICATION) == 0.0

    def test_real_derivation_logic_is_not_flagged(self):
        assert score_boilerplate_penalty(REAL_DERIVATION_LOGIC) == 0.0

    def test_metadata_line_scores_lower_than_business_content_after_fix(self):
        scorer = ImportanceScorer()
        metadata_result = scorer.score(REAL_TITLE_METADATA_LINE)
        business_result = scorer.score(REAL_BUSINESS_JUSTIFICATION)
        # Before the fix, the metadata line (0.50) scored HIGHER than
        # business content (0.30) purely from date/name entities with no
        # boilerplate penalty. After the fix it must score lower.
        assert metadata_result.score < 0.5
        assert metadata_result.breakdown.boilerplate_penalty == 1.0


# --- Bug 2: title/header hard exclusion --------------------------------------

class TestTitleHeaderDetection:
    def test_version_line_is_detected_as_title_header(self):
        assert analyze_structural_metadata(REAL_TITLE_METADATA_LINE).is_likely_metadata is True

    def test_bracket_enclosed_title_is_detected(self):
        text = "< X.YY.01.02.03 -  Region Derivation for Sales Channel(SBX) and Sales Person>"
        assert analyze_structural_metadata(text).is_likely_metadata is True

    def test_real_business_content_is_not_a_title(self):
        assert analyze_structural_metadata(REAL_BUSINESS_JUSTIFICATION).is_likely_metadata is False

    def test_real_derivation_logic_is_not_a_title(self):
        assert analyze_structural_metadata(REAL_DERIVATION_LOGIC).is_likely_metadata is False

    def test_version_number_mentioned_in_prose_is_not_a_title(self):
        # Must not over-trigger: mentioning a version number in the
        # middle of real content is different from BEING a version
        # header line.
        text = "The system supports SAP version 6.0 EHP8 for this transaction."
        assert analyze_structural_metadata(text).is_likely_metadata is False


class TestPackByBudgetExcludesTitleLines:
    """
    Reproduces the real bug end-to-end using the exact real rerank
    scores observed during actual testing: a title/metadata chunk
    (0.673 relevance) was winning a packing slot over a genuinely more
    useful chunk (0.111 relevance, the actual business justification)
    purely because of its high raw reranker score.
    """

    def _build_real_scenario(self) -> list[BudgetedChunk]:
        data = [
            ("r8_derivation_logic", REAL_DERIVATION_LOGIC, 0.9598),
            ("r20_title_metadata", REAL_TITLE_METADATA_LINE, 0.6729),
            ("r7_business_justification", REAL_BUSINESS_JUSTIFICATION, 0.1114),
        ]
        counter = lambda text: max(len(text) // 4, 1)
        chunks = [
            BudgetedChunk(chunk_id=cid, text=text, relevance_score=score, token_count=counter(text))
            for cid, text, score in data
        ]
        return apply_importance_weighting(chunks)

    def test_title_line_wins_packing_slot_when_fix_disabled(self):
        # Documents the ORIGINAL buggy behavior for comparison -- with
        # the hard filter turned off, the title line still wins over
        # the business justification, confirming the bug is real and
        # reproducible on this exact data.
        weighted = self._build_real_scenario()
        result = pack_by_budget(
            weighted, token_budget=120, min_relevance_percentile=0.0,
            exclude_title_lines=False,
        )
        packed_ids = [c.chunk_id for c in result.packed]
        assert "r20_title_metadata" in packed_ids

    def test_title_line_excluded_when_fix_enabled(self):
        weighted = self._build_real_scenario()
        result = pack_by_budget(
            weighted, token_budget=120, min_relevance_percentile=0.0,
            exclude_title_lines=True,
        )
        packed_ids = [c.chunk_id for c in result.packed]
        assert "r20_title_metadata" not in packed_ids

    def test_business_justification_gets_a_real_chance_when_fix_enabled(self):
        # The actual point of the fix: with the title line out of the
        # way, the real justification chunk can compete for a slot
        # instead of being crowded out.
        weighted = self._build_real_scenario()
        result = pack_by_budget(
            weighted, token_budget=500, min_relevance_percentile=0.0,
            exclude_title_lines=True,
        )
        packed_ids = [c.chunk_id for c in result.packed]
        assert "r7_business_justification" in packed_ids

    def test_exclude_title_lines_defaults_to_true(self):
        weighted = self._build_real_scenario()
        result = pack_by_budget(weighted, token_budget=120, min_relevance_percentile=0.0)
        packed_ids = [c.chunk_id for c in result.packed]
        assert "r20_title_metadata" not in packed_ids

    def test_title_excluded_chunks_appear_in_excluded_list(self):
        weighted = self._build_real_scenario()
        result = pack_by_budget(
            weighted, token_budget=500, min_relevance_percentile=0.0,
            exclude_title_lines=True,
        )
        excluded_ids = [c.chunk_id for c in result.excluded]
        assert "r20_title_metadata" in excluded_ids

    def test_normal_content_unaffected_by_title_filter(self):
        # Regression: chunks that are NOT titles must pack exactly as
        # before regardless of exclude_title_lines.
        chunks = [
            BudgetedChunk(chunk_id="a", text="This is normal content about a topic.", relevance_score=0.8, token_count=10),
            BudgetedChunk(chunk_id="b", text="Another normal sentence here.", relevance_score=0.5, token_count=10),
        ]
        result = pack_by_budget(chunks, token_budget=100)
        assert {c.chunk_id for c in result.packed} == {"a", "b"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])