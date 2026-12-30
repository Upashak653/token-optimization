"""
context_optimizer/compressor.py

Extractive semantic compression: shrinks a chunk of text to fit a token
budget by dropping the LOWEST-importance sentences first, using the same
ImportanceScorer signals as rag_budgeter (numeric facts, named entities,
quotes are protected; boilerplate/filler is cut first).

This is deliberately NOT abstractive compression (no LLM rewrite). It's
sentence-level selection — a knapsack over sentences instead of chunks,
using the same "sort by value-density, greedily fill budget" approach as
rag_budgeter.pack_by_budget. That symmetry is intentional: both modules
solve "which units of text earn their token cost", just at different
granularity (chunks vs. sentences).

Known limitation: this is extractive, not semantic rewriting. Dropping a
sentence can occasionally orphan a pronoun or connective reference in a
kept sentence (e.g. keeping "It was authorized." after dropping the
sentence that established what "it" refers to). Rule-based extractive
compression cannot fully solve this — only an LLM rewrite pass could
guarantee referential coherence, which is out of scope here by design
(no LLM call per compression, matching the rest of this project's
cost-first philosophy). Flag compressed output for a human/LLM review
pass if coherence is critical for the downstream use case.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .importance_scorer import ImportanceScorer

DEFAULT_TOKEN_ESTIMATOR: Callable[[str], int] = lambda text: max(len(text) // 4, 1)

# Sentence splitter: splits on ./!/? (optionally followed by a closing
# quote mark) then whitespace and a capital letter or end of string.
# Deliberately simple (no NLP dependency) — good enough for well-formed
# prose, will under-split on abbreviations (e.g. "Dr. Smith") but that's
# a rare, low-cost failure mode (an abbreviation just gets scored as
# part of a longer sentence). The optional quote-mark group is what lets
# this split correctly after a sentence-ending quotation, e.g.
# '"I did not authorize this." We appreciate...' — without it, the
# quote mark sits between the period and the whitespace/capital lookhead
# and the split silently fails, merging two unrelated sentences.
# Python's re module requires fixed-width lookbehind, so "optional
# trailing quote" is expressed as two fixed-width alternatives (no quote
# / with quote) rather than a single variable-width lookbehind. Either
# way the quote mark, if present, stays attached to the sentence it
# closes rather than being consumed by the split itself.
_SENTENCE_SPLIT_RE = re.compile(
    r'(?:(?<=[.!?])|(?<=[.!?]["\u201d\']))\s+(?=[A-Z]|$)'
)


@dataclass
class CompressionResult:
    original_text: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    retained_sentences: list[str]
    dropped_sentences: list[str]

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.compressed_tokens

    @property
    def compression_ratio_pct(self) -> float:
        """Percentage of original tokens REMOVED. 0 = no compression,
        100 = everything dropped."""
        if self.original_tokens == 0:
            return 0.0
        return round((self.tokens_saved / self.original_tokens) * 100, 1)


def split_sentences(text: str) -> list[str]:
    """Split text into sentences. Strips whitespace, drops empty
    fragments. Not NLP-grade (see module docstring) but dependency-free
    and fast."""
    if not text or not text.strip():
        return []
    raw = _SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in raw if s.strip()]


@dataclass
class SemanticCompressor:
    scorer: ImportanceScorer | None = None
    token_counter: Callable[[str], int] = DEFAULT_TOKEN_ESTIMATOR

    def __post_init__(self) -> None:
        self._scorer = self.scorer or ImportanceScorer()

    def compress(self, text: str, *, token_budget: int) -> CompressionResult:
        """
        Score every sentence in `text` by importance, then greedily keep
        the highest value-density (importance / token_count) sentences
        until token_budget is exhausted — same algorithm shape as
        rag_budgeter.pack_by_budget, applied at sentence granularity.

        Retained sentences are reassembled in ORIGINAL order (not score
        order) to preserve as much readability/flow as extractive
        compression allows.

        If the full text already fits the budget, it's returned
        unchanged (no need to drop anything).
        """
        original_tokens = self.token_counter(text)

        if token_budget <= 0:
            return CompressionResult(
                original_text=text,
                compressed_text="",
                original_tokens=original_tokens,
                compressed_tokens=0,
                retained_sentences=[],
                dropped_sentences=split_sentences(text),
            )

        sentences = split_sentences(text)
        if not sentences:
            return CompressionResult(
                original_text=text,
                compressed_text="",
                original_tokens=original_tokens,
                compressed_tokens=0,
                retained_sentences=[],
                dropped_sentences=[],
            )

        if original_tokens <= token_budget:
            return CompressionResult(
                original_text=text,
                compressed_text=text,
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                retained_sentences=sentences,
                dropped_sentences=[],
            )

        # Score each sentence with position context so lead/closing
        # sentences retain their usual mild boost.
        scored = self._scorer.score_batch(sentences)
        token_counts = [self.token_counter(s) for s in sentences]

        # Rank by value-density (importance per token), same shape as
        # rag_budgeter.pack_by_budget's relevance_score / token_count.
        indices = list(range(len(sentences)))
        indices.sort(
            key=lambda i: (scored[i].score / token_counts[i]) if token_counts[i] else 0,
            reverse=True,
        )

        keep = set()
        used = 0
        for i in indices:
            if used + token_counts[i] <= token_budget:
                keep.add(i)
                used += token_counts[i]

        retained = [sentences[i] for i in range(len(sentences)) if i in keep]
        dropped = [sentences[i] for i in range(len(sentences)) if i not in keep]
        compressed_text = " ".join(retained)

        return CompressionResult(
            original_text=text,
            compressed_text=compressed_text,
            original_tokens=original_tokens,
            compressed_tokens=self.token_counter(compressed_text) if retained else 0,
            retained_sentences=retained,
            dropped_sentences=dropped,
        )