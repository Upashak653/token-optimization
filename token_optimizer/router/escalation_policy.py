"""
router/escalation_policy.py

Protective policies for when things go wrong: rate limits (HTTP 429 / TPM
exceeded), or a request that's too large/complex for the current
approach. Defines a step-down ladder rather than a single fallback, so
the system degrades gracefully instead of hard-failing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ThrottleAction(str, Enum):
    RETRY_WITH_BACKOFF = "retry_with_backoff"
    SLICE_CONTEXT = "slice_context"
    APPLY_COMPRESSION = "apply_compression"
    ROUTE_TO_FALLBACK_MODEL = "route_to_fallback_model"
    ROUTE_TO_FALLBACK_REGION = "route_to_fallback_region"
    FAIL = "fail"


@dataclass
class EscalationStep:
    action: ThrottleAction
    detail: str = ""


@dataclass
class EscalationPolicy:
    """
    Ordered ladder of responses to rate-limit/throttling errors. Each
    retry attempt advances one step down the ladder rather than repeating
    the same failed strategy — retrying the exact same oversized request
    against the same rate-limited endpoint just burns the retry budget.
    """

    max_attempts: int = 4
    backoff_base_seconds: float = 1.0
    fallback_model: str | None = None
    ladder: list[ThrottleAction] = field(
        default_factory=lambda: [
            ThrottleAction.RETRY_WITH_BACKOFF,
            ThrottleAction.SLICE_CONTEXT,
            ThrottleAction.APPLY_COMPRESSION,
            ThrottleAction.ROUTE_TO_FALLBACK_MODEL,
            ThrottleAction.FAIL,
        ]
    )

    def backoff_delay(self, attempt: int) -> float:
        """Exponential backoff with attempt starting at 1."""
        return self.backoff_base_seconds * (2 ** (attempt - 1))

    def next_step(self, attempt: int) -> EscalationStep:
        """
        attempt is 1-indexed (first failure = attempt 1, meaning we're
        deciding the response AFTER the 1st failure, i.e. ladder[0]).
        """
        if attempt < 1:
            raise ValueError("attempt must be >= 1")

        index = min(attempt - 1, len(self.ladder) - 1)
        action = self.ladder[index]

        detail = ""
        if action == ThrottleAction.RETRY_WITH_BACKOFF:
            detail = f"wait {self.backoff_delay(attempt):.1f}s then retry"
        elif action == ThrottleAction.SLICE_CONTEXT:
            detail = "reduce context depth (drop lowest-relevance chunks first)"
        elif action == ThrottleAction.APPLY_COMPRESSION:
            detail = "apply history/context compression before retrying"
        elif action == ThrottleAction.ROUTE_TO_FALLBACK_MODEL:
            detail = f"route to fallback model: {self.fallback_model or 'not configured'}"
        elif action == ThrottleAction.FAIL:
            detail = f"exhausted {self.max_attempts} attempts, surface error to caller"

        return EscalationStep(action=action, detail=detail)

    def should_continue(self, attempt: int) -> bool:
        return attempt <= self.max_attempts