"""
output_controller/verbosity_classifier.py

Two related but distinct jobs:

1. Predict how verbose a response is LIKELY to be, based on the query
   itself (cheap heuristics, no LLM call — an LLM call to decide "should
   I call the LLM verbosely" defeats the purpose).
2. Given a target JSON schema's complexity, compute a tight
   max_output_tokens ceiling so generation can't run away into a long
   ramble even if the model tries — this is the "Dynamic Output Token
   Ceilings" feature.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, get_args, get_type_hints

from pydantic import BaseModel

# Cheap heuristic signals — query shapes that tend to provoke long,
# explanatory answers vs short, factual/structured ones.
_VERBOSE_SIGNAL_PATTERNS = [
    r"\bexplain\b",
    r"\bwhy\b",
    r"\bdescribe\b",
    r"\bhow does\b",
    r"\bwalk me through\b",
    r"\bin detail\b",
    r"\belaborate\b",
]
_TERSE_SIGNAL_PATTERNS = [
    r"\bwhat is\b",
    r"\byes or no\b",
    r"\bclassify\b",
    r"\bextract\b",
    r"\bcategorize\b",
    r"\bone word\b",
]


class VerbosityLevel(str, Enum):
    TERSE = "terse"       # classification/extraction — short, structured
    MODERATE = "moderate"  # default
    VERBOSE = "verbose"   # explanatory — needs room


def classify_verbosity(query_text: str) -> VerbosityLevel:
    """
    Rule-based classification, deliberately no LLM call. Good enough to
    pick a token ceiling tier — doesn't need to be perfect, just needs to
    avoid the two failure modes: truncating a genuinely complex answer,
    or leaving 2000 tokens of headroom on a one-word classification task.
    """
    text = query_text.lower()
    verbose_hits = sum(1 for p in _VERBOSE_SIGNAL_PATTERNS if re.search(p, text))
    terse_hits = sum(1 for p in _TERSE_SIGNAL_PATTERNS if re.search(p, text))

    if terse_hits > verbose_hits:
        return VerbosityLevel.TERSE
    if verbose_hits > 0:
        return VerbosityLevel.VERBOSE
    return VerbosityLevel.MODERATE


# Base token ceilings per verbosity tier — starting points, tune against
# your own observed output lengths rather than trusting these blindly.
_VERBOSITY_TOKEN_CEILINGS: dict[VerbosityLevel, int] = {
    VerbosityLevel.TERSE: 150,
    VerbosityLevel.MODERATE: 500,
    VerbosityLevel.VERBOSE: 1500,
}


def adaptive_output_ceiling(query_text: str) -> int:
    """Predicted max_output_tokens based on query shape alone."""
    level = classify_verbosity(query_text)
    return _VERBOSITY_TOKEN_CEILINGS[level]


@dataclass
class SchemaComplexity:
    field_count: int
    has_nested_models: bool
    has_list_fields: bool


def _contains_basemodel(type_hint: Any) -> bool:
    """
    True if type_hint IS a BaseModel subclass, or is a Union/Optional
    that contains one (e.g. Optional[SomeModel] == Union[SomeModel, None]).
    A plain `isinstance(t, type) and issubclass(t, BaseModel)` check
    misses the Optional case entirely, since typing.Union[...] is not
    itself a `type` instance — Optional[NestedModel] is an extremely
    common pattern, so this needs to be handled explicitly rather than
    silently under-detecting nested complexity.
    """
    if isinstance(type_hint, type) and issubclass(type_hint, BaseModel):
        return True
    args = get_args(type_hint)
    return any(_contains_basemodel(arg) for arg in args)


def _contains_list(type_hint: Any) -> bool:
    """Same Optional-aware detection as _contains_basemodel, applied to
    list origin checks — Optional[list[str]] should count as a list
    field too, not just a bare list[str]."""
    if getattr(type_hint, "__origin__", None) is list:
        return True
    args = get_args(type_hint)
    return any(_contains_list(arg) for arg in args)


def _analyze_schema_complexity(schema: type[BaseModel]) -> SchemaComplexity:
    hints = get_type_hints(schema)
    field_count = len(hints)
    has_nested = any(_contains_basemodel(t) for t in hints.values())
    has_list = any(_contains_list(t) for t in hints.values())
    return SchemaComplexity(
        field_count=field_count, has_nested_models=has_nested, has_list_fields=has_list
    )


def schema_based_output_ceiling(schema: type[BaseModel], *, tokens_per_field: int = 40) -> int:
    """
    Estimates a tight max_output_tokens from schema shape rather than a
    flat guess. Nested models and list fields get extra headroom since
    they expand to more JSON structure than a flat scalar field.

    This is deliberately conservative-but-generous: too tight truncates
    valid JSON mid-object (worse than wasting a few tokens), too loose
    defeats the point of a dynamic ceiling. Tune tokens_per_field against
    your actual schemas' observed output sizes.
    """
    complexity = _analyze_schema_complexity(schema)
    base = complexity.field_count * tokens_per_field
    if complexity.has_nested_models:
        base = int(base * 1.5)
    if complexity.has_list_fields:
        base = int(base * 2.0)  # lists can repeat arbitrarily — most generous multiplier
    return max(base, 100)  # floor — never go below room for a minimal valid object