"""Rule-based sentence/chunk importance scoring.
 
Design goals (matching the rest of token_optimizer):
- Deterministic, no LLM call per decision (cheap, fast, testable).
- Each signal is its own pure function returning a 0..1 partial score,
  so each one gets an isolated unit test.
- Final score is a weighted combination, easy to re-tune without
  touching signal logic.
"""
from __future__ import annotations
from dataclasses import dataclass
from .importance_model import ImportanceResult, SignalBreakdown

import re

# --- Signal weights -------------------------------------------------------
# Tunable. Must not need to sum to 1.0 — final score is clamped to [0, 1].
WEIGHTS = {
    "numeric_entity": 0.30,
    "named_entity": 0.20,
    "quoted_statement": 0.25,
    "boilerplate_penalty": 0.15,  # subtracted, not added
    "position": 0.10,
}

_NUMERIC_ENTITY_RE = re.compile(
    r"""
    (\$\s?\d[\d,]*(\.\d+)?)               # currency: $52,000 / $52,000.00
    |(\b\d[\d,]*(\.\d+)?\s?%)             # percentages
    |(\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b)  # dates: 18/08/2026, 18-08-26
    |(\b\d{1,2}\s+\w+\s+\d{4}\b)          # dates: 18 Aug 2026
    |(\b\d+[\d,]*\b)                      # bare numbers / IDs
    """,
    re.VERBOSE,
)
 
_NAMED_ENTITY_RE = re.compile(
    r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b"
)

_TECH_CODE_RE = re.compile(r"\b[A-Z]{2,}(?:[-_][A-Z0-9]+)+\b|\b[A-Z]{2,}\d+\b")

_QUOTE_RE = re.compile(r'["\u201c\u201d][^"\u201c\u201d]{3,}["\u201c\u201d]')
 
_BOILERPLATE_PHRASES = (
    "hello",
    "hi there",
    "thank you for",
    "thanks for",
    "i hope this message finds you well",
    "please note that",
    "please be advised",
    "we appreciate your",
    "dear ",
    "best regards",
    "kind regards",
    "sincerely",
    "just wanted to",
    "as a reminder",
)

_DOC_METADATA_PATTERNS = (
    r"^\s*version\s+v?\.?\d",
    r"\bcr owner\b",
    r"\bdocument status\b",
    r"\bauthored by\b",
    r"\bunder review\b",
    r"\bpost approval\b",
    r"\bsigning to confirm\b",
    r"\backnowledgement of receipt\b",
    r"\bacceptance criteria\b",
    r"\bdeliverable quality log\b",
    r"\bsharepoint\b",
    r"\bsolution manager\b",
    r"\bprogramme document management process\b",
)
 
# --- Individual signal scorers ---------------------------------------------
 
def score_numeric_entities(sentence: str) -> float:
    """Boost sentences containing currency, percentages, dates, or IDs.
 
    Returns 0..1: capped at 1.0 after 3+ matches so one sentence stuffed
    with numbers doesn't dominate purely on count.
    """
    matches = _NUMERIC_ENTITY_RE.findall(sentence)
    count = sum(1 for m in matches if any(m))
    return min(count/ 3.0,1.0)

def score_named_entities(sentence: str)->float:
    """Boost sentences containing likely proper nouns (capitalized words
    not at sentence start).
 
    Skips the first word of the sentence since capitalization there is
    just English grammar, not a signal of a named entity.
    """
    words= sentence.strip().split()
    if len(words)<=1: return 0.0
    rest = " ".join(words[1:])
    proper_noun_matches = _NAMED_ENTITY_RE.findall(rest)
    tech_code_matches = _TECH_CODE_RE.findall(sentence)
    total = len(proper_noun_matches) + len(tech_code_matches)
    return min(total/ 2.0,1.0)

def score_quoted_statement(sentence: str) -> float:
    """Boost sentences containing a direct quote (e.g. a customer's own
    words), which usually carry high fidelity-critical information."""
    return 1.0 if _QUOTE_RE.search(sentence) else 0.0


def score_boilerplate_penalty(sentence: str) -> float:
    """Return a penalty in 0..1 for generic greeting/filler phrasing.
 
    This is subtracted from the combined score, not added.
    """
    lowered = sentence.strip().lower()
    for phrase in _BOILERPLATE_PHRASES:
        if lowered.startswith(phrase) or phrase in lowered: return 1.0
    for pattern in _DOC_METADATA_PATTERNS:
        if re.search(pattern, lowered): return 1.0
    return 0.0

def score_position(index: int, total: int) ->float:
    """Mild boost for the first and last sentence in a block, which tend
    to carry topic sentences / conclusions.
 
    `total` <= 1 returns 1.0 (a single sentence is both first and last).
    """
    if total <= 1:                          return 1.0
    if index == 0 or index == total - 1:    return 1.0
    return 0.0

# --- Combination ------------------------------------------------------------

@dataclass
class ImportanceScorer:

    weights: dict[str, float] | None = None
    def __post_init__(self) -> None:
        self._weights = self.weights or WEIGHTS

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


    def score(
        self,
        sentence: str,
        index: int = 0,
        total: int = 1,
    ) -> ImportanceResult:
        """Score a single sentence. `index`/`total` are optional position
        context — pass them when scoring within a larger block via
        `score_batch`, otherwise the sentence is treated as standalone.
        """
        breakdown = SignalBreakdown(
            numeric_entity_score=score_numeric_entities(sentence),
            named_entity_score=score_named_entities(sentence),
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
        return [
            self.score(s, index=i, total=total)
            for i, s in enumerate(sentences)
        ]