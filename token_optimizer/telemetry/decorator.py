"""
telemetry/decorator.py

@track_tokens wraps a function that calls the Gemini SDK and transparently
logs a TokenUsageRecord after the call completes. Works on both sync and
async functions so it can wrap FastAPI endpoints and plain scripts alike.

The decorator never blocks the response path on telemetry failure: if
extraction or the sink write throws, we log and continue rather than
breaking the caller's actual request.
"""

from __future__ import annotations

import functools
import inspect
import logging
import time
from typing import Any, Callable, TypeVar

from .models import ModelProvider, PricingTier, TokenUsageRecord
from .sink import MetricsSink, SQLiteMetricsSink

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

# Module-level default sink so call sites don't have to wire one through
# manually. Override via configure_sink() at app startup if needed.
_default_sink: MetricsSink | None = None


def _get_default_sink() -> MetricsSink:
    global _default_sink
    if _default_sink is None:
        _default_sink = SQLiteMetricsSink()
    return _default_sink


def configure_sink(sink: MetricsSink) -> None:
    global _default_sink
    _default_sink = sink


# Gemini's long-context breakpoint. Extend/parameterize per-model if
# different models use different thresholds.
LONG_CONTEXT_THRESHOLD = 128_000


def _extract_gemini_usage(response: Any) -> dict[str, int]:
    """
    Pulls token counts out of a google-genai SDK response object.
    Centralized here so if the SDK's usage_metadata shape changes, there's
    exactly one place to fix it.
    """
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        raise ValueError(
            "Response has no usage_metadata — is this a Gemini SDK response?"
        )
    return {
        "input_tokens": getattr(usage, "prompt_token_count", 0) or 0,
        "output_tokens": getattr(usage, "candidates_token_count", 0) or 0,
        "cached_tokens": getattr(usage, "cached_content_token_count", 0) or 0,
    }


def _resolve_tier(input_tokens: int) -> PricingTier:
    return (
        PricingTier.LONG_CONTEXT
        if input_tokens > LONG_CONTEXT_THRESHOLD
        else PricingTier.STANDARD
    )


def _build_record(
    *,
    endpoint_name: str,
    model_name: str,
    provider: ModelProvider,
    usage: dict[str, int],
    latency_ms: int,
) -> TokenUsageRecord:
    input_tokens = usage["input_tokens"]
    cached_tokens = usage.get("cached_tokens", 0)
    return TokenUsageRecord(
        endpoint_name=endpoint_name,
        provider=provider,
        model_name=model_name,
        input_tokens=input_tokens,
        output_tokens=usage["output_tokens"],
        cached_tokens=cached_tokens,
        pricing_tier=_resolve_tier(input_tokens),
        cache_hit=cached_tokens > 0,
        latency_ms=latency_ms,
    )


def track_tokens(
    *,
    endpoint_name: str,
    model_name: str,
    provider: ModelProvider = ModelProvider.GEMINI,
    sink: MetricsSink | None = None,
) -> Callable[[F], F]:
    """
    Usage:

        @track_tokens(endpoint_name="acme.chat.answer", model_name="gemini-2.5-flash")
        def call_gemini(prompt: str):
            return client.models.generate_content(...)

    Assumes the wrapped function returns the raw SDK response object
    (the one carrying `.usage_metadata`), or a value from which the
    response can be recovered — for non-standard return shapes, wrap
    at a lower level or adapt _extract_gemini_usage.
    """

    def decorator(func: F) -> F:

        def _log(response: Any, elapsed_ms: int) -> None:
            try:
                usage = _extract_gemini_usage(response)
                record = _build_record(
                    endpoint_name=endpoint_name,
                    model_name=model_name,
                    provider=provider,
                    usage=usage,
                    latency_ms=elapsed_ms,
                )
                (sink or _get_default_sink()).write(record)
            except Exception:
                # Telemetry must never break the actual API call.
                logger.exception(
                    "token telemetry failed for endpoint=%s", endpoint_name
                )

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                start = time.perf_counter()
                response = await func(*args, **kwargs)
                elapsed_ms = int((time.perf_counter() - start) * 1000)
                _log(response, elapsed_ms)
                return response

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            response = func(*args, **kwargs)
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            _log(response, elapsed_ms)
            return response

        return sync_wrapper  # type: ignore[return-value]

    return decorator