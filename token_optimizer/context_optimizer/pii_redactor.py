"""
context_optimizer/pii_redactor.py

Detects and redacts PII (names, emails, phone numbers, credit cards,
SSNs) before text is sent to an LLM, replacing each detected span with a
numbered token (<PERSON_1>, <EMAIL_ADDRESS_1>, ...). The real values are
NOT returned to the caller directly -- they're stored server-side keyed
by a short redaction_id, the same reversible pattern already used by
reversible_compressor.py (compress now, retrieve original later by ID).
This matters because returning the raw PII mapping straight back in an
API response would round-trip real PII through request/response logs,
error trackers, and telemetry -- exactly the kind of accidental leakage
this module exists to prevent.

Uses Microsoft Presidio (presidio-analyzer + presidio-anonymizer) under
the hood, which itself uses spaCy for NLP. Model loading is LAZY --
constructing a PIIRedactor must not force Presidio's AnalyzerEngine (and
the spaCy model underneath it) to load; only the first .redact() call
does. This matches the lazy-load contract used by every other
model-backed module in this project (reranker.py, _RealEmbedder,
LLMLinguaCompressor) -- a module-level singleton that initializes at
IMPORT time (as an earlier draft of this module did) would silently
reintroduce the exact startup-cost problem those modules were
deliberately designed to avoid.

KNOWN ENVIRONMENT CAVEAT (found during testing, not assumed): Presidio's
email-address recognizer attempts to fetch a live public-suffix list
from publicsuffix.org at runtime for domain validation. In a sandboxed
or network-restricted environment this fetch can fail -- it degraded
gracefully in testing (still correctly detected EMAIL_ADDRESS spans),
but this has not been verified across all possible restricted-network
deployment scenarios (e.g. a corporate environment with a strict
outbound proxy). Test in your actual deployment environment before
relying on this in production, not just in local dev.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from presidio_analyzer import RecognizerResult

DEFAULT_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "LOCATION",
    "IP_ADDRESS",
    "URL",
    "US_BANK_NUMBER",
    "IBAN_CODE",
]


class MappingStore(Protocol):
    def put(self, redaction_id: str, mapping: dict[str, str]) -> None: ...
    def get(self, redaction_id: str) -> dict[str, str] | None: ...


@dataclass
class InMemoryMappingStore:
    _data: dict[str, dict[str, str]] = field(default_factory=dict)

    def put(self, redaction_id: str, mapping: dict[str, str]) -> None:
        self._data[redaction_id] = mapping

    def get(self, redaction_id: str) -> dict[str, str] | None:
        return self._data.get(redaction_id)


@dataclass
class RedactionResult:
    redacted_text: str
    redaction_id: str
    entity_counts: dict[str, int]


class PIIRedactor:
    def __init__(
        self,
        *,
        entities: list[str] | None = None,
        language: str = "en",
        store: MappingStore | None = None,
    ) -> None:
        self._entities = entities or DEFAULT_ENTITIES
        self._language = language
        self._store = store or InMemoryMappingStore()
        self._analyzer = None  # lazy

    def _load_analyzer(self):
        if self._analyzer is None:
            try:
                from presidio_analyzer import AnalyzerEngine
            except ImportError as exc:
                raise ImportError(
                    "presidio-analyzer not installed. Run: "
                    "pip install presidio-analyzer presidio-anonymizer"
                ) from exc
            self._analyzer = AnalyzerEngine()
        return self._analyzer

    def _filter_overlapping_results(
        self, results: list[RecognizerResult]
    ) -> list[RecognizerResult]:
        """
        Sorts results by score (descending) and span length (descending)
        to keep the highest-quality non-overlapping spans.
        """
        # Highest score first; longer span breaks ties
        sorted_results = sorted(
            results,
            key=lambda r: (r.score, r.end - r.start),
            reverse=True,
        )

        filtered: list[RecognizerResult] = []
        for res in sorted_results:
            # Check if current span overlaps with any already-accepted span
            overlaps = any(
                not (res.end <= kept.start or res.start >= kept.end)
                for kept in filtered
            )
            if not overlaps:
                filtered.append(res)

        return filtered

    def redact(self, text: str) -> RedactionResult:
        analyzer = self._load_analyzer()
        raw_results = analyzer.analyze(
            text=text, entities=self._entities, language=self._language
        )

        # Remove overlapping spans before applying string mutations
        clean_results = self._filter_overlapping_results(raw_results)

        # Process right-to-left so indices of earlier spans remain valid
        results = sorted(clean_results, key=lambda r: r.start, reverse=True)

        mapping: dict[str, str] = {}
        counter: dict[str, int] = {}
        redacted_text = text

        for result in results:
            entity_type = result.entity_type
            original_value = text[result.start : result.end]
            count = counter.get(entity_type, 0) + 1
            counter[entity_type] = count
            token = f"<{entity_type}_{count}>"
            mapping[token] = original_value
            redacted_text = (
                redacted_text[: result.start]
                + token
                + redacted_text[result.end :]
            )

        redaction_id = str(uuid.uuid4())
        self._store.put(redaction_id, mapping)

        return RedactionResult(
            redacted_text=redacted_text,
            redaction_id=redaction_id,
            entity_counts=dict(counter),
        )

    def restore(self, text: str, redaction_id: str) -> str | None:
        mapping = self._store.get(redaction_id)
        if mapping is None:
            return None

        restored = text
        for token, original_value in sorted(
            mapping.items(), key=lambda kv: len(kv[0]), reverse=True
        ):
            restored = restored.replace(token, original_value)
        return restored