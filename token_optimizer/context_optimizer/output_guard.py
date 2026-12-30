"""
context_optimizer/output_guard.py

The complementary half to prompt_guard.py: prompt_guard.py checks what
goes INTO an LLM (secrets, injection attempts in retrieved content);
this module checks what comes BACK OUT of an LLM, before it reaches a
user. This is the standard "input guard + output guard" shape used by
every real guardrails platform researched for this project (NeMo
Guardrails, Lakera Guard) -- guarding only one direction leaves a real
gap: an LLM can leak PII it was never directly given (inferred/
hallucinated), echo a banned phrase, or include a malicious link, none
of which an input-only guard would ever see.

Three scanners, deliberately chosen after testing each one directly:

  1. BanSubstrings -- pure string/regex matching, no model, no network.
     Confirmed working offline. Catches literal phrases you never want
     in an output (e.g. internal-only markers, confidential labels).

  2. Sensitive -- PII leak detection in the LLM's response (the same
     category pii_redactor.py protects on the way IN; this protects on
     the way OUT, catching cases where the LLM inferred or fabricated
     PII that was never in the input at all). Needs a HuggingFace NER
     model on first use -- same network-dependent pattern as
     PromptGuard's injection scanner, so it's wrapped the same way.

  3. MaliciousURLs -- flags known-malicious or suspicious links in the
     LLM's output before a user could click them. Also needs a
     HuggingFace classifier model on first use.

Same lazy-loading and graceful-degradation contract as prompt_guard.py:
constructing OutputGuard loads nothing; each scanner loads on first
use; a scanner that fails to load (e.g. no network access) is marked
unavailable rather than crashing the whole guard, and every OTHER
scanner keeps working independently.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logging.getLogger("llm_guard").setLevel(logging.ERROR)


@dataclass
class OutputGuardResult:
    is_safe: bool
    sanitized_output: str
    triggered_scanners: list[str]
    sensitive_scanner_available: bool
    malicious_urls_scanner_available: bool


class OutputGuard:
    """
    Lazy-loaded wrapper around llm-guard's BanSubstrings, Sensitive,
    and MaliciousURLs output scanners. Constructing this loads nothing;
    each scanner loads independently on first use.
    """

    def __init__(self, banned_substrings: list[str] | None = None) -> None:
        # Default banned substrings kept short and generic -- callers
        # should pass their own list for anything domain-specific
        # (internal project codenames, client names, etc).
        self._banned_substrings = banned_substrings or [
            "confidential",
            "internal use only",
            "do not distribute",
        ]
        self._ban_substrings_scanner = None
        self._sensitive_scanner = None
        self._sensitive_scanner_load_failed = False
        self._malicious_urls_scanner = None
        self._malicious_urls_scanner_load_failed = False

    def _load_ban_substrings_scanner(self):
        if self._ban_substrings_scanner is None:
            from llm_guard.output_scanners import BanSubstrings

            self._ban_substrings_scanner = BanSubstrings(
                substrings=self._banned_substrings, match_type="str"
            )
        return self._ban_substrings_scanner

    def _load_sensitive_scanner(self):
        if self._sensitive_scanner is None and not self._sensitive_scanner_load_failed:
            try:
                from llm_guard.output_scanners import Sensitive

                self._sensitive_scanner = Sensitive()
            except Exception:
                self._sensitive_scanner_load_failed = True
        return self._sensitive_scanner

    def _load_malicious_urls_scanner(self):
        if self._malicious_urls_scanner is None and not self._malicious_urls_scanner_load_failed:
            try:
                from llm_guard.output_scanners import MaliciousURLs

                self._malicious_urls_scanner = MaliciousURLs()
            except Exception:
                self._malicious_urls_scanner_load_failed = True
        return self._malicious_urls_scanner

    def scan(self, prompt: str, output: str) -> OutputGuardResult:
        """
        prompt: the original user prompt/query that produced this
        output -- required by llm-guard's output-scanner interface
        (some scanners, like Relevance, would compare prompt vs output;
        BanSubstrings/Sensitive/MaliciousURLs here don't use it deeply,
        but the interface requires it for consistency with the rest of
        the library).

        output: the LLM's response text to scan before it reaches a
        user.
        """
        triggered: list[str] = []
        sanitized = output

        ban_scanner = self._load_ban_substrings_scanner()
        sanitized, ban_valid, _ = ban_scanner.scan(prompt, sanitized)
        if not ban_valid:
            triggered.append("banned_substrings")

        sensitive_scanner = self._load_sensitive_scanner()
        sensitive_available = sensitive_scanner is not None
        if sensitive_scanner is not None:
            sanitized, sensitive_valid, _ = sensitive_scanner.scan(prompt, sanitized)
            if not sensitive_valid:
                triggered.append("sensitive")

        urls_scanner = self._load_malicious_urls_scanner()
        urls_available = urls_scanner is not None
        if urls_scanner is not None:
            sanitized, urls_valid, _ = urls_scanner.scan(prompt, sanitized)
            if not urls_valid:
                triggered.append("malicious_urls")

        return OutputGuardResult(
            is_safe=(len(triggered) == 0),
            sanitized_output=sanitized,
            triggered_scanners=triggered,
            sensitive_scanner_available=sensitive_available,
            malicious_urls_scanner_available=urls_available,
        )