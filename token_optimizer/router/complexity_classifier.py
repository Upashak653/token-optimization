"""
router/complexity_classifier.py

Profiles incoming prompt complexity and picks a model tier — cheap/fast
model for simple tasks, premium model reserved for genuinely complex
reasoning. Rule-based, no LLM call to make this decision (an LLM call to
decide "which LLM should I call" defeats the purpose, same principle as
verbosity_classifier).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

# Signals that suggest genuine reasoning complexity, not just verbosity.
#
# NOTE: the "analyze/analyzing" pattern uses a non-capturing GROUP with
# alternation `(?:e|ing)`, not a character class `[e|ing]`. A character
# class matches any ONE of the listed characters (so [e|ing] matches a
# single e, |, i, n, or g) — it does NOT perform alternation. The
# original version of this pattern silently failed to match "analyzing"
# for that reason (it only matched "analyze" by coincidence, since 'e'
# happens to be in the character class). Fixed here.
_COMPLEX_SIGNAL_PATTERNS = [
    r"\banalyz(?:e|ing)\b",
    r"\bcompare and contrast\b",
    r"\breason(ing)? through\b",
    r"\bstep[- ]by[- ]step\b",
    r"\bcontract\b",
    r"\blegal\b",
    r"\bfinancial model\b",
    r"\bmulti[- ]step\b",
    r"\bdebug\b",
    r"\barchitecture\b",
]
_SIMPLE_SIGNAL_PATTERNS = [
    r"\bclassify\b",
    r"\bcategorize\b",
    r"\bextract\b",
    r"\byes or no\b",
    r"\btranslate\b",
    r"\bsummarize in one\b",
    r"^\s*what is\b",
]


class ComplexityTier(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"


@dataclass
class RoutingDecision:
    tier: ComplexityTier
    recommended_model: str
    reason: str


# Model tier mapping — override via core.config.Settings for your actual
# deployed model names rather than hardcoding here permanently.
_TIER_MODEL_MAP: dict[ComplexityTier, str] = {
    ComplexityTier.SIMPLE: "gemini-2.5-flash",
    ComplexityTier.MODERATE: "gemini-2.5-flash",
    ComplexityTier.COMPLEX: "gemini-2.5-pro",
}


def classify_complexity(
    query_text: str, *, context_token_count: int = 0
) -> RoutingDecision:
    """
    Combines textual signals with context size — a request with a huge
    attached context (e.g. a full contract) leans complex even if the
    query phrasing itself looks simple ("summarize this"), because large
    context increases the chance the task needs real reasoning over the
    material rather than surface-level pattern matching.
    """
    text = query_text.lower()
    complex_hits = sum(1 for p in _COMPLEX_SIGNAL_PATTERNS if re.search(p, text))
    simple_hits = sum(1 for p in _SIMPLE_SIGNAL_PATTERNS if re.search(p, text))

    # Large context is itself a complexity signal, independent of phrasing.
    large_context = context_token_count > 20_000

    if complex_hits > 0 or large_context:
        tier = ComplexityTier.COMPLEX
        reason = (
            f"{complex_hits} complexity signal(s) matched"
            if complex_hits
            else f"large context ({context_token_count:,} tokens)"
        )
    elif simple_hits > 0 and complex_hits == 0:
        tier = ComplexityTier.SIMPLE
        reason = f"{simple_hits} simple-task signal(s) matched"
    else:
        tier = ComplexityTier.MODERATE
        reason = "no strong signal either way, defaulting to moderate"

    return RoutingDecision(
        tier=tier, recommended_model=_TIER_MODEL_MAP[tier], reason=reason
    )