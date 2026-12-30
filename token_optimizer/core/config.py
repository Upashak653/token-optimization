"""
core/config.py

Single source of truth for runtime configuration. Every other module that
needs an API key, a default model, or a tunable threshold reads it from
here — not from os.environ directly scattered across files. That's what
makes swapping environments (dev/staging/prod) or rotating keys a one-file
change.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict



class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Provider credentials
    gemini_api_key: str = ""
    anthropic_api_key: str = ""

    # Defaults — call sites should still allow override, these are fallbacks
    default_model: str = "gemini-2.5-flash"
    default_endpoint_name: str = "unnamed"

    # Telemetry
    sqlite_db_path: str = "token_usage.db"

    # Context optimizer thresholds (mirrors context_optimizer defaults —
    # kept here too so they're centrally tunable without hunting per-file)
    min_cacheable_tokens: int = 32_768
    long_context_threshold: int = 128_000
    history_keep_recent_turns: int = 6
    history_condense_threshold_tokens: int = 3_000

    # Router (Phase 4, referenced now so config shape is stable early)
    router_default_model: str = "gemini-2.5-flash"
    router_escalation_model: str = "gemini-2.5-pro"


_settings: Settings | None = None


def get_settings() -> Settings:
    """
    Lazy singleton — avoids re-reading .env on every import, but still
    testable (tests can monkeypatch _settings or construct Settings()
    directly rather than going through this accessor).
    """
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings

DEFAULT_RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
DEFAULT_LLMLINGUA_MODEL_NAME = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"