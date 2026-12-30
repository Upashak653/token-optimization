"""
context_optimizer/history_compressor.py

Manages long-running conversation token growth. Strategy: keep the last
K turns verbatim (recency matters for coherence), and once the older
history exceeds a token threshold, collapse it into a single dense
summary turn instead of sending the full transcript every request.

Deliberately requires an injected `summarize_fn` rather than importing a
provider client directly — this module shouldn't know or care which model
does the summarization. Use a CHEAP model for this (Gemini Flash, not
Pro) per the architecture principle: don't let an optimization step
erode the savings it's supposed to create.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

Role = Literal["user", "assistant", "system"]


@dataclass
class Turn:
    role: Role
    content: str
    token_count: int = 0  # set by caller's tokenizer, or estimated


@dataclass
class CondensedHistory:
    summary_turn: Turn | None  # None if nothing needed condensing yet
    recent_turns: list[Turn]
    turns_condensed: int
    tokens_before: int
    tokens_after: int

    @property
    def tokens_saved(self) -> int:
        return max(self.tokens_before - self.tokens_after, 0)

    def as_message_list(self) -> list[Turn]:
        """What to actually send to the model this request."""
        if self.summary_turn is None:
            return self.recent_turns
        return [self.summary_turn, *self.recent_turns]


SummarizeFn = Callable[[list[Turn]], str]


def _estimate_tokens(text: str) -> int:
    return max(len(text) // 4, 1)


def condense_history(
    turns: list[Turn],
    *,
    keep_recent: int = 6,
    condense_threshold_tokens: int = 3000,
    summarize_fn: SummarizeFn,
) -> CondensedHistory:
    """
    turns: full conversation so far, oldest first.
    keep_recent: number of most recent turns to always keep verbatim.
    condense_threshold_tokens: only condense older history once it exceeds
        this many tokens — avoids paying a summarization call for short
        conversations that don't need it yet.
    summarize_fn: injected callable that takes the older turns and returns
        a dense summary string. Caller wires this to a cheap model call.
    """
    tokens_before = sum(t.token_count or _estimate_tokens(t.content) for t in turns)

    if len(turns) <= keep_recent:
        return CondensedHistory(
            summary_turn=None,
            recent_turns=turns,
            turns_condensed=0,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
        )

    # Note: turns[:-keep_recent] / turns[-keep_recent:] would silently
    # break when keep_recent == 0, since -0 == 0 in Python and the slice
    # meanings swap (turns[:-0] becomes turns[:0], not "everything").
    # Explicit branching avoids relying on negative-index slicing at the
    # zero boundary.
    if keep_recent > 0:
        older = turns[:-keep_recent]
        recent = turns[-keep_recent:]
    else:
        older = turns
        recent = []

    older_tokens = sum(t.token_count or _estimate_tokens(t.content) for t in older)
    if older_tokens < condense_threshold_tokens:
        # Not worth condensing yet — the summarization call itself has a
        # cost, don't pay it for a small amount of old history.
        return CondensedHistory(
            summary_turn=None,
            recent_turns=turns,
            turns_condensed=0,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
        )

    summary_text = summarize_fn(older)
    summary_turn = Turn(
        role="system",
        content=f"[Conversation summary of {len(older)} earlier turns]: {summary_text}",
        token_count=_estimate_tokens(summary_text),
    )

    tokens_after = summary_turn.token_count + sum(
        t.token_count or _estimate_tokens(t.content) for t in recent
    )

    return CondensedHistory(
        summary_turn=summary_turn,
        recent_turns=recent,
        turns_condensed=len(older),
        tokens_before=tokens_before,
        tokens_after=tokens_after,
    )