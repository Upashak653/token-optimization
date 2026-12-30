"""
context_optimizer/structural_metadata_detector.py

Domain-independent replacement for the template-keyword-based title/metadata
detection in importance_scorer.py. That earlier fix (_TITLE_HEADER_
PATTERNS, _DOC_METADATA_PATTERNS) worked by matching specific phrases
("CR Owner", "Version V.01", "SharePoint") -- real, evidence-based, but
tied to ONE document template family (one SAP functional spec
format). A document from a different domain (e.g. a GenAI/ML technical
writeup) uses entirely different metadata vocabulary ("Model:
gpt-4-turbo", "License: MIT", "# Introduction") and would silently slip
past every one of those patterns, reproducing the same underlying bug
under a new disguise.

This module detects the STRUCTURAL SHAPE of metadata/title lines
instead of specific words, using three domain-independent signals:

  1. Key:Value density -- "Label: Value" pairs (Status: Draft, Author:
     Sarah, Model: GPT-4, Version: 2.1) share the same shape regardless
     of subject matter. A line that's mostly colon-separated
     label/value pairs is metadata, whatever the labels say. The value
     after the colon must be SHORT and terminate soon (comma, period,
     or end of string) -- NOT continue into a long unbounded clause.
     This distinction was necessary after a real false positive: real
     technical content routinely uses colons to introduce explanatory
     clauses ("Logic to derive values: Pick the values from COPA-KAUFN
     and pass the same to VBPA-VBELN...") which are structurally
     colon-separated but are NOT short label:value pairs -- the "value"
     there is a full continuing sentence, not a short atomic value like
     "Sam" or "Draft" or "2.1.0". Measuring raw colon density alone
     could not distinguish these two real cases (both landed at ~0.23
     density); requiring the matched value itself to be short and
     properly terminated is what actually separates them.

  2. Low verb density -- a real informative sentence makes a claim and
     therefore has a main verb ("the system derives...", "training
     requires..."). A title/label rarely does ("Version 2.1",
     "Introduction", "Model Card", "CR Owner: Sam"). Requires spaCy
     for real POS tagging; falls back to a cruder heuistic (common verb
     suffix/word check) if spaCy isn't installed, since this module
     should degrade gracefully rather than hard-require a dependency
     just to make an importance-scoring decision.

  3. Short line, no terminal punctuation -- headers/labels are
     typically brief and don't end in a period the way sentences do.

None of these signals alone is reliable (e.g. a short real sentence
without a period could exist); combining them raises confidence. This
is still a heuristic, not a certainty -- verified against BOTH real
ACME data (must still catch what the keyword-based version caught) AND
synthetic GenAI-style metadata (proves it generalizes beyond the
original domain), documented in the accompanying test file.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Common English verb-ish suffixes, used ONLY as a fallback signal when
# spaCy isn't available. Crude compared to real POS tagging, but better
# than no fallback at all -- catches most present/past tense verbs.
_VERB_SUFFIX_PATTERN = re.compile(
    r"\b\w+(?:ed|ing)\b|"
    r"\b(?:is|are|was|were|be|been|has|have|had|do|does|did|"
    r"can|could|will|would|should|must|shall|may|might|"
    r"requires|derives|creates|updates|maintains|supports|includes|"
    r"provides|enables|allows|processes|generates)\b",
    re.IGNORECASE,
)

_KEY_VALUE_PATTERN = re.compile(
    r"\b[A-Za-z][A-Za-z0-9 ]{1,25}:\s*[A-Za-z0-9][A-Za-z0-9\-/. ]{0,20}(?=[,.\n]|$)"
)


def _count_key_value_matches(text: str) -> int:
    return len(_KEY_VALUE_PATTERN.findall(text))


@dataclass
class StructuralMetadataSignals:
    key_value_density: float  # fraction of the line matched by key:value pairs
    has_low_verb_density: bool
    is_short_and_unpunctuated: bool
    is_likely_metadata: bool


def _estimate_key_value_density(text: str) -> float:
    """Fraction of the text's character length covered by key:value
    matches -- a line that's ENTIRELY "Status: Draft, Author: X, Date: Y"
    scores near 1.0; a line with one incidental colon scores low."""
    if not text.strip():
        return 0.0
    matches = _KEY_VALUE_PATTERN.findall(text)
    matched_chars = sum(len(m) for m in matches)
    return min(matched_chars / len(text), 1.0)


def _has_low_verb_density(text: str, nlp=None) -> bool:
    """
    True if the text has few or no verbs relative to its length --
    labels/titles rarely contain a real predicate. Uses real spaCy POS
    tagging when an nlp pipeline is provided; falls back to a crude
    suffix-based heuristic otherwise.
    """
    words = text.split()
    if not words:
        return True
    if len(words) > 25:
        # Long passages are very unlikely to be pure titles/metadata
        # regardless of verb count -- avoid false positives on long,
        # genuinely verb-sparse but still substantive content.
        return False

    if nlp is not None:
        doc = nlp(text)
        verb_count = sum(1 for token in doc if token.pos_ in ("VERB", "AUX"))
        return verb_count == 0

    verb_like = _VERB_SUFFIX_PATTERN.findall(text)
    return len(verb_like) == 0


def _is_short_and_unpunctuated(text: str, max_words: int = 20) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    words = stripped.split()
    ends_with_period = stripped.endswith((".", "!", "?"))
    return len(words) <= max_words and not ends_with_period


def analyze_structural_metadata(
    text: str,
    *,
    nlp=None,
    key_value_threshold: float = 0.3,
    min_key_value_matches: int = 2,
) -> StructuralMetadataSignals:
    """
    Combines the structural signals into an overall is_likely_metadata
    verdict. `nlp` is an optional pre-loaded spaCy pipeline for real verb
    detection; omit it to use the cruder fallback.

    is_likely_metadata is True if ANY of:
      - key:value DENSITY is high (a short line that's almost entirely
        "Label: Value"), OR
      - key:value COUNT is >= min_key_value_matches (catches multi-field
        metadata written as a run-on sentence, e.g. "Version V.01 ...
        Document status: Under Review. CR Owner: Sam." -- three fields
        concatenated into one 24-word sentence with terminal
        punctuation, which fails a pure density/short-line check but is
        still structurally metadata: found via data-driven testing, where
        an earlier version of this function correctly generalized to
        synthetic short-label metadata but REGRESSED on this exact real
        multi-field ACME line -- density alone (0.23) narrowly missed
        the 0.3 threshold, and the length/punctuation checks don't hold
        for concatenated multi-field metadata), OR
      - the line is both short/unpunctuated AND has no verbs (a single
        short title/label, the original synthetic-GenAI-style case).
    """
    kv_density = _estimate_key_value_density(text)
    kv_count = _count_key_value_matches(text)
    low_verb = _has_low_verb_density(text, nlp=nlp)
    short_unpunctuated = _is_short_and_unpunctuated(text)

    is_metadata = (
        (kv_density >= key_value_threshold)
        or (kv_count >= min_key_value_matches)
        or (low_verb and short_unpunctuated)
    )

    return StructuralMetadataSignals(
        key_value_density=kv_density,
        has_low_verb_density=low_verb,
        is_short_and_unpunctuated=short_unpunctuated,
        is_likely_metadata=is_metadata,
    )