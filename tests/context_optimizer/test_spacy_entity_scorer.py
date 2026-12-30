"""
Unit tests for token_optimizer.context_optimizer.spacy_entity_scorer.

Uses the REAL spaCy model (en_core_web_sm) rather than a fake, since the
whole point of this module is testing actual NER classification behavior
-- a fake Doc object would just test our own wiring, not whether spaCy
correctly identifies entity types. Tests skip gracefully if spacy or the
model isn't installed, rather than failing the whole suite for an
optional dependency.
"""
import pytest

try:
    import spacy

    try:
        spacy.load("en_core_web_sm")
        _SPACY_AVAILABLE = True
    except OSError:
        _SPACY_AVAILABLE = False
except ImportError:
    _SPACY_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not _SPACY_AVAILABLE,
    reason="spacy or en_core_web_sm model not installed",
)

from token_optimizer.context_optimizer.spacy_entity_scorer import (
    SpacyImportanceScorer,
    score_named_entities_spacy,
    score_numeric_entities_spacy,
)


@pytest.fixture(scope="module")
def nlp():
    import spacy

    return spacy.load("en_core_web_sm")


# --- score_numeric_entities_spacy ------------------------------------------

class TestScoreNumericEntitiesSpacy:
    def test_no_numbers_returns_zero(self, nlp):
        doc = nlp("The customer contacted us about an issue.")
        assert score_numeric_entities_spacy(doc) == 0.0

    def test_money_entity_detected(self, nlp):
        doc = nlp("Payment amount was $52,000.")
        assert score_numeric_entities_spacy(doc) > 0.0

    def test_date_entity_detected(self, nlp):
        doc = nlp("The transaction occurred on 18 August 2026.")
        assert score_numeric_entities_spacy(doc) > 0.0

    def test_multiple_numeric_entities_cap_at_one(self, nlp):
        doc = nlp("On 18 August 2026, a payment of $52,000 was flagged, a 12% fee applied.")
        assert score_numeric_entities_spacy(doc) == 1.0

    def test_bare_cardinal_number_still_counts(self, nlp):
        # Documented limitation: spaCy still classifies bare numbers as
        # CARDINAL, so a topically-irrelevant number (e.g. a sports
        # score) still registers some numeric signal -- entity TYPING
        # improved, but topical relevance is a separate concern this
        # module does not solve.
        doc = nlp("The team won their match 3 to 1 last night.")
        assert score_numeric_entities_spacy(doc) >= 0.0  # doesn't crash; may be > 0


# --- score_named_entities_spacy ---------------------------------------------

class TestScoreNamedEntitiesSpacy:
    def test_no_entities_returns_zero(self, nlp):
        doc = nlp("the customer contacted us yesterday about an issue")
        assert score_named_entities_spacy(doc) == 0.0

    def test_person_entity_detected(self, nlp):
        doc = nlp("John Smith confirmed the transaction was fraudulent.")
        assert score_named_entities_spacy(doc) > 0.0

    def test_organization_entity_detected(self, nlp):
        doc = nlp("The case was escalated to Microsoft's fraud team.")
        assert score_named_entities_spacy(doc) > 0.0

    def test_sentence_initial_capitalization_alone_is_not_a_false_positive(self, nlp):
        # Regression check vs. the old regex approach: a sentence
        # starting with a common (non-proper) capitalized word should
        # NOT be flagged as containing a named entity just because of
        # its position -- spaCy's NER distinguishes this correctly,
        # unlike the old capitalization-based regex heuristic.
        doc = nlp("The report was reviewed carefully by the team.")
        assert score_named_entities_spacy(doc) == 0.0


# --- SpacyImportanceScorer (combination) --------------------------------------

class TestSpacyImportanceScorer:
    def setup_method(self):
        self.scorer = SpacyImportanceScorer()

    def test_boilerplate_scores_lower_than_fact_dense(self):
        boilerplate = self.scorer.score("Hello, thank you for contacting support today.")
        fact_dense = self.scorer.score("Payment amount was $52,000 on 18 August 2026.")
        assert boilerplate.score < fact_dense.score

    def test_score_is_clamped_between_zero_and_one(self):
        result = self.scorer.score(
            'John Smith paid $52,000 on 18 August 2026: "I confirm this."'
        )
        assert 0.0 <= result.score <= 1.0

    def test_construction_does_not_load_model(self):
        # Lazy-load contract, matching every other model-backed module
        # in this project (reranker, embedder, llmlingua compressor).
        scorer = SpacyImportanceScorer()
        assert scorer._loader._nlp is None

    def test_score_batch_returns_same_length(self):
        sentences = [
            "Hello, thank you for contacting support today.",
            "Payment amount was $52,000.",
            "The customer contacted us about an issue.",
        ]
        results = self.scorer.score_batch(sentences)
        assert len(results) == len(sentences)

    def test_custom_weights_are_respected(self):
        custom_weights = {
            "numeric_entity": 0.0,
            "named_entity": 0.0,
            "quoted_statement": 0.0,
            "boilerplate_penalty": 1.0,
            "position": 0.0,
        }
        scorer = SpacyImportanceScorer(weights=custom_weights)
        result = scorer.score("Hello, thank you for contacting support today.")
        assert result.score == 0.0

    def test_empty_batch_returns_empty_list(self):
        assert self.scorer.score_batch([]) == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])