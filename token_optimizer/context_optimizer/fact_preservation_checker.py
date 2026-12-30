"""
context_optimizer/fact_preservation_checker.py

A deterministic, no-LLM-call alternative to answer-quality validation.
compression_fidelity.py checks whether original and compressed text are
TOPICALLY/STRUCTURALLY similar via embeddings -- it cannot tell "$52,000"
from "$25,000" if the surrounding sentence structure is unchanged, since
embeddings encode meaning-SHAPE, not verified facts (see that module's
own documented limitation). An LLM-as-a-judge could catch this, but
costs real tokens/API calls per check -- rejected for now in favor of
this: extract HARD FACTS (dollar amounts, percentages, dates, bare
numeric IDs) from the original text, then verify each one still
literally appears in the compressed text. No interpretation needed --
either "$52,000" is still there or it isn't.

This is deliberately narrower in scope than an LLM judge: it catches
DROPPED or ALTERED numeric/date facts specifically (the highest-stakes,
most objectively-checkable class of compression error), not general
meaning drift, tone changes, or subtler factual claims embedded in
prose without an extractable number/date. It complements
compression_fidelity.py rather than replacing it -- fidelity catches
gross topical drift for free; this catches fact-level drift for free;
neither alone is complete, and both together still don't require any
LLM call or API key.

Reuses the same numeric-entity regex pattern already built and tested
in importance_scorer.py, extended here to CAPTURE the matched values
(not just score their presence) so each one can be individually
checked for survival in the compressed text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Same shape as importance_scorer.py's _NUMERIC_ENTITY_RE, but each
# alternative is its own capture group here so extract_facts() can
# report WHICH kind of fact each match is (currency/percent/date/id),
# not just that a match occurred.
_FACT_PATTERNS = {
    "currency": re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?"),
    "percentage": re.compile(r"\b\d[\d,]*(?:\.\d+)?\s?%"),
    "date_slash": re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    "date_written": re.compile(r"\b\d{1,2}\s+[A-Za-z]+\s+\d{4}\b"),
    "bare_number": re.compile(r"\b\d{2,}[\d,]*\b"),  # 2+ digits -- skips single digits (too common/noisy)
}


@dataclass
class ExtractedFact:
    fact_type: str
    value: str


@dataclass
class FactPreservationResult:
    total_facts: int
    preserved_facts: list[ExtractedFact]
    missing_facts: list[ExtractedFact]
    preservation_rate: float
    is_fully_preserved: bool


def extract_facts(text: str) -> list[ExtractedFact]:
    """
    Extracts currency amounts, percentages, dates (both slash and
    written form), and bare multi-digit numbers from text. Order of
    checking matters: currency/percentage/date patterns are checked
    BEFORE bare_number, and any span already matched by an earlier
    pattern is excluded from bare_number matches, so "$52,000" is
    reported once as currency, not also as a redundant bare_number.
    """
    facts: list[ExtractedFact] = []
    claimed_spans: list[tuple[int, int]] = []

    for fact_type in ("currency", "percentage", "date_slash", "date_written"):
        pattern = _FACT_PATTERNS[fact_type]
        for match in pattern.finditer(text):
            facts.append(ExtractedFact(fact_type=fact_type, value=match.group().strip()))
            claimed_spans.append(match.span())

    def _overlaps_claimed(span: tuple[int, int]) -> bool:
        return any(span[0] < end and span[1] > start for start, end in claimed_spans)

    for match in _FACT_PATTERNS["bare_number"].finditer(text):
        if not _overlaps_claimed(match.span()):
            facts.append(ExtractedFact(fact_type="bare_number", value=match.group().strip()))

    return facts


def check_fact_preservation(original_text: str, compressed_text: str) -> FactPreservationResult:
    """
    Extracts facts from original_text, checks each one for literal
    (exact substring) presence in compressed_text. A fact "survives" if
    its exact string appears anywhere in the compressed text -- this is
    deliberately strict (no fuzzy/normalized matching) since the whole
    point is catching cases where a number was ALTERED, not just
    reformatted; loosening the match would risk treating "$52,000" and
    "$25,000" as "close enough."

    Facts with duplicate (fact_type, value) pairs in the original are
    deduplicated before checking -- a dollar amount mentioned twice in
    the original only needs to survive once in the compressed version
    to count as preserved.
    """
    raw_facts = extract_facts(original_text)

    seen: set[tuple[str, str]] = set()
    unique_facts: list[ExtractedFact] = []
    for fact in raw_facts:
        key = (fact.fact_type, fact.value)
        if key not in seen:
            seen.add(key)
            unique_facts.append(fact)

    preserved: list[ExtractedFact] = []
    missing: list[ExtractedFact] = []

    for fact in unique_facts:
        if fact.value in compressed_text:
            preserved.append(fact)
        else:
            missing.append(fact)

    total = len(unique_facts)
    rate = len(preserved) / total if total > 0 else 1.0

    return FactPreservationResult(
        total_facts=total,
        preserved_facts=preserved,
        missing_facts=missing,
        preservation_rate=rate,
        is_fully_preserved=(len(missing) == 0),
    )