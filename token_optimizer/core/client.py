"""
core/client.py

Thin wrapper around the Gemini SDK. This is the ONE seam every other
module builds on — the telemetry decorator wraps functions that call
through here, cache_manager's actual create/get calls happen here, and
the future router (Phase 4) selects which model this client targets.

Deliberately thin: this module does NOT do token counting, cost
calculation, deduplication, or budgeting — those are separate concerns
in telemetry/ and context_optimizer/. This module's only job is talking
to the Gemini API and managing server-side cache objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import get_settings

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover
    genai = None
    genai_types = None


class GeminiClientError(RuntimeError):
    pass


@dataclass
class GenerateResult:
    """
    Normalized return shape from a generate call. Wraps the raw SDK
    response so callers (and the telemetry decorator) have a stable
    interface even if the underlying SDK's response object changes shape
    across versions.
    """

    text: str
    raw_response: Any  # the actual SDK response — telemetry decorator reads .usage_metadata off this


class GeminiClient:
    """
    Wraps google-genai's Client. Construct once (e.g. at app startup) and
    reuse — don't build a new client per-request.
    """

    def __init__(self, api_key: str | None = None) -> None:
        if genai is None:
            raise GeminiClientError(
                "google-genai package not installed. Run: "
                "pip install google-genai --break-system-packages"
            )
        settings = get_settings()
        resolved_key = api_key or settings.gemini_api_key
        if not resolved_key:
            raise GeminiClientError(
                "No Gemini API key provided — set gemini_api_key in .env "
                "or pass api_key explicitly."
            )
        self._client = genai.Client(api_key=resolved_key)

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        system_instruction: str | None = None,
        cached_content_name: str | None = None,
        response_schema: Any | None = None,
        max_output_tokens: int | None = None,
    ) -> GenerateResult:
        """
        Single generation call. Returns the raw SDK response alongside
        extracted text so the @track_tokens decorator (which expects the
        raw response with .usage_metadata) can wrap functions that return
        this GenerateResult by reading `.raw_response`.

        cached_content_name: pass the provider_cache_name from a
        CacheHandle (context_optimizer.cache_manager) to reuse a
        server-side cache instead of resending static context.
        """
        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if cached_content_name:
            config_kwargs["cached_content"] = cached_content_name
        if response_schema is not None:
            config_kwargs["response_schema"] = response_schema
            config_kwargs["response_mime_type"] = "application/json"
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = max_output_tokens

        config = genai_types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

        response = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        )
        return GenerateResult(text=response.text, raw_response=response)

    def create_cache(
        self,
        *,
        model: str,
        content: str,
        ttl_seconds: int = 3600,
        system_instruction: str | None = None,
    ) -> str:
        """
        Creates a server-side context cache. Returns the provider's cache
        name (e.g. 'cachedContents/abc123') — pass this to
        CacheLifecycleManager.register() to track it locally, and to
        generate(cached_content_name=...) on subsequent calls.

        Caller is responsible for checking
        CacheLifecycleManager.should_cache(token_count) BEFORE calling
        this — this method doesn't re-check the 32,768 token minimum
        itself, since it has no way to count tokens without an extra
        round trip.
        """
        cache = self._client.caches.create(
            model=model,
            config=genai_types.CreateCachedContentConfig(
                contents=content,
                system_instruction=system_instruction,
                ttl=f"{ttl_seconds}s",
            ),
        )
        return cache.name

    def delete_cache(self, cache_name: str) -> None:
        self._client.caches.delete(name=cache_name)


_default_client: GeminiClient | None = None


def get_client() -> GeminiClient:
    """Lazy singleton, mirrors core.config.get_settings()."""
    global _default_client
    if _default_client is None:
        _default_client = GeminiClient()
    return _default_client