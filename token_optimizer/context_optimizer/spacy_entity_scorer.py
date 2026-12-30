"""
context_optimizer/spacy_entity_scorer.py

Upgrades ImportanceScorer's numeric/named entity signals from regex
guessing to real Named Entity Recognition (spaCy). This is a sibling
scorer, not a replacement -- ImportanceScorer's regex-based version
stays the default (zero dependencies, instant), and SpacyImportanceScorer
is an opt-in upgrade for callers who've installed spaCy and want more
accurate entity typing.

What actually improves with real NER vs. regex:
  - Regex "numeric entity" detection just checks "does this look like a
    number/date/currency pattern" -- it can't distinguish a genuinely
    relevant date/amount from an unrelated number. E.g. the stress-test
    finding: "Sports scores: ... 3-1 ..." got flagged as containing a
    valuable numeric entity purely because "3-1" matches a digit
    pattern, even though it's a completely unrelated sports score, not
    a business-relevant fact.
  - Regex "named entity" detection just checks "is this word
    capitalized" -- it can't tell "John Smith" (a person, genuinely
    likely to matter) from "The Quarterly Report" (capitalized common
    nouns, not really a named entity) or a sentence-initial capital
    that's just grammar, not a name.
  - spaCy's NER classifies into real categories (PERSON, ORG, GPE, DATE,
    MONEY, CARDINAL, PERCENT, etc.), so scoring can weight by actual
    entity type rather than surface pattern-matching.

IMPORTANT HONEST LIMITATION: even real NER does not fully solve the
"Sports scores: 3-1" problem. spaCy will likely still tag "3-1" (or
similar) as a CARDINAL number -- NER identifies WHAT KIND of entity
something is, not WHETHER it's relevant to the current query/topic.
Topical relevance is a different job (reranker.py, context_router.py),
not something entity typing alone can fix. This upgrade improves entity
TYPE precision (distinguishing money/dates/people from bare numbers),
which is a real, separate improvement -- but it is not a substitute for
relevance scoring.

Model loading is lazy (matching every other model-backed module in this
project) -- constructing SpacyImportanceScorer must not force a model
load; only the first .score() call does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .importance_model import ImportanceResult, SignalBreakdown
from .importance_scorer import (
    WEIGHTS,
    score_boilerplate_penalty,
    score_position,
    score_quoted_statement,
)

if TYPE_CHECKING:
    from spacy.language import Language as _SpacyLanguage

DEFAULT_SPACY_MODEL = "en_core_web_sm"

# Entity labels spaCy assigns that represent hard, business-relevant
# facts -- dates, amounts, quantities. Distinct from named entities
# (people/orgs/places) below.
_NUMERIC_ENTITY_LABELS = {"MONEY", "DATE", "TIME", "PERCENT", "CARDINAL", "ORDINAL", "QUANTITY"}

# Entity labels representing named people/organizations/places -- the
# spaCy equivalent of the old regex's "capitalized word" heuristic, but
# type-aware.
_NAMED_ENTITY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "FAC", "NORP"}


class _SpacyModelLoader:
    """Lazy-loaded spaCy pipeline, shared across scorer instances that
    opt to share one (e.g. via the API service's startup state)."""

    def __init__(self, model_name: str = DEFAULT_SPACY_MODEL) -> None:
        self._model_name = model_name
        self._nlp = None

    def _load(self) -> "_SpacyLanguage":
        if self._nlp is None:
            try:
                import spacy
            except ImportError as exc:
                raise ImportError(
                    "spacy not installed. Run: pip install spacy && "
                    f"python -m spacy download {self._model_name}"
                ) from exc
            try:
                self._nlp = spacy.load(self._model_name)
            except OSError as exc:
                raise OSError(
                    f"spaCy model '{self._model_name}' not downloaded. Run: "
                    f"python -m spacy download {self._model_name}"
                ) from exc
        return self._nlp

    def __call__(self, text: str):
        nlp = self._load()
        return nlp(text)


def score_numeric_entities_spacy(doc) -> float:
    """
    doc: a spaCy Doc (already processed). Counts entities typed as
    money/date/time/percent/cardinal/ordinal/quantity, capped at 1.0
    after 3+ matches -- same capping behavior as the regex version, for
    comparable score magnitudes.
    """
    count = sum(1 for ent in doc.ents if ent.label_ in _NUMERIC_ENTITY_LABELS)
    return min(count / 3.0, 1.0)


def score_named_entities_spacy(doc) -> float:
    """
    doc: a spaCy Doc. Counts entities typed as person/org/place, capped
    at 1.0 after 2+ matches -- same capping as the regex version.
    """
    count = sum(1 for ent in doc.ents if ent.label_ in _NAMED_ENTITY_LABELS)
    return min(count / 2.0, 1.0)


@dataclass
class SpacyImportanceScorer:
    """
    Drop-in alternative to ImportanceScorer with spaCy-based entity
    detection. Same .score() / .score_batch() interface and same
    combination weights, so callers can swap between the two without
    changing anything downstream (rag_budgeter.apply_importance_weighting
    etc. only care about the returned score/breakdown shape, not which
    scorer produced it).
    """

    model_name: str = DEFAULT_SPACY_MODEL
    weights: dict[str, float] | None = None

    def __post_init__(self) -> None:
        self._weights = self.weights or WEIGHTS
        self._loader = _SpacyModelLoader(self.model_name)

    def _combine(self, breakdown: SignalBreakdown) -> float:
        w = self._weights
        raw = (
            breakdown.numeric_entity_score * w["numeric_entity"]
            + breakdown.named_entity_score * w["named_entity"]
            + breakdown.quoted_statement_score * w["quoted_statement"]
            + breakdown.position_score * w["position"]
            - breakdown.boilerplate_penalty * w["boilerplate_penalty"]
        )
        return max(0.0, min(1.0, raw))

    def score(self, sentence: str, index: int = 0, total: int = 1) -> ImportanceResult:
        doc = self._loader(sentence)
        breakdown = SignalBreakdown(
            numeric_entity_score=score_numeric_entities_spacy(doc),
            named_entity_score=score_named_entities_spacy(doc),
            quoted_statement_score=score_quoted_statement(sentence),
            boilerplate_penalty=score_boilerplate_penalty(sentence),
            position_score=score_position(index, total),
        )
        return ImportanceResult(
            sentence=sentence,
            score=self._combine(breakdown),
            breakdown=breakdown,
        )

    def score_batch(self, sentences: list[str]) -> list[ImportanceResult]:
        total = len(sentences)
        return [self.score(s, index=i, total=total) for i, s in enumerate(sentences)]