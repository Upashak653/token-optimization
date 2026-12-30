"""
context_optimizer/prompt_guard.py

Wraps Protect AI's open-source llm-guard library (MIT licensed) to add
two real capabilities this project genuinely lacked before:

  1. Secrets detection -- catches API keys, AWS credentials, and other
     high-entropy secrets accidentally embedded in a document BEFORE it
     reaches an LLM. A real, distinct risk from PII (personal data) --
     a leaked API key is a security incident, not a privacy one, and
     pii_redactor.py's Presidio-based detection has zero coverage for
     this category.

  2. Prompt injection detection -- catches attempts to hijack the LLM's
     behavior via text embedded in retrieved documents ("ignore previous
     instructions...", "you are now in developer mode...", etc). This is
     a known, real risk specific to RAG pipelines: untrusted retrieved
     content reaching an LLM as if it were trusted context.

Both scanners are lazy-loaded (constructing PromptGuard does not load
any model), matching the pattern already used by PIIRedactor,
CrossEncoderReranker, and _RealEmbedder in this project -- for the same
reason: avoid paying model-load cost until a feature is actually used.

IMPORTANT ENVIRONMENT NOTE: the PromptInjection scanner downloads a
real classifier model from HuggingFace Hub on first use. In a network-
restricted environment (no huggingface.co access), that scanner will
fail to initialize. This module handles that failure gracefully --
injection scanning becomes unavailable but does not crash the whole
guard, and the failure is surfaced explicitly in the result rather than
silently skipped. The Secrets scanner is regex-based and needs no
network access or model download at all.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

# llm-guard logs at INFO/DEBUG by default via structlog -- quiet it down
# to match this project's existing logging posture (silent unless
# something's actually wrong).
logging.getLogger("llm_guard").setLevel(logging.ERROR)


@dataclass
class GuardResult:
    is_safe: bool
    sanitized_text: str
    triggered_scanners: list[str]
    injection_scanner_available: bool


class PromptGuard:
    """
    Lazy-loaded wrapper around llm-guard's Secrets and PromptInjection
    scanners. Constructing this does NOT load either scanner's model --
    only the first .scan() call does, matching this project's existing
    lazy-load contract for every other model-backed module.
    """

    def __init__(self) -> None:
        self._secrets_scanner = None
        self._injection_scanner = None
        self._injection_scanner_load_failed = False

    def _load_secrets_scanner(self):
        if self._secrets_scanner is None:
            from llm_guard.input_scanners import Secrets

            self._secrets_scanner = Secrets()
        return self._secrets_scanner

    def _load_injection_scanner(self):
        """
        Returns the scanner, or None if it failed to load (e.g. no
        network access to download the classifier model). Only
        attempts the load once per PromptGuard instance -- repeated
        failures are cached, not retried on every scan call.
        """
        if self._injection_scanner is None and not self._injection_scanner_load_failed:
            try:
                from llm_guard.input_scanners import PromptInjection
                from llm_guard.input_scanners.prompt_injection import MatchType

                self._injection_scanner = PromptInjection(match_type=MatchType.FULL)
            except Exception:
                # Model download failed (no network, HF Hub unreachable,
                # etc) -- degrade gracefully rather than crash the whole
                # guard. Secrets scanning still works independently.
                self._injection_scanner_load_failed = True

        return self._injection_scanner

    def scan(self, text: str) -> GuardResult:
        """
        Runs both scanners (secrets always; injection if its model
        loaded successfully) and combines the results. sanitized_text
        comes from the secrets scanner's auto-redaction (e.g. an API
        key replaced with '******') -- injection detection flags text
        as unsafe but does not rewrite it, since there's no safe
        "redacted" version of a prompt injection attempt to fall back
        to.
        """
        triggered: list[str] = []

        secrets_scanner = self._load_secrets_scanner()
        sanitized_text, secrets_valid, _secrets_risk = secrets_scanner.scan(text)
        if not secrets_valid:
            triggered.append("secrets")

        injection_scanner = self._load_injection_scanner()
        injection_available = injection_scanner is not None
        if injection_scanner is not None:
            _, injection_valid, _injection_risk = injection_scanner.scan(text)
            if not injection_valid:
                triggered.append("prompt_injection")

        return GuardResult(
            is_safe=(len(triggered) == 0),
            sanitized_text=sanitized_text,
            triggered_scanners=triggered,
            injection_scanner_available=injection_available,
        )