"""
context_optimizer/content_type_router.py

Detects whether a piece of content is JSON, code, or prose, and routes
it to a compressor suited to that content type. compressor.py's
SemanticCompressor is sentence-based (splits on ./!/?, scores whole
sentences) -- that logic doesn't apply to JSON (no sentences) or code
(splitting mid-statement breaks syntax). This module doesn't replace
SemanticCompressor; it decides WHEN to use it vs. a different, simpler
strategy.

JSON compression here is intentionally simple (whitespace minification +
truncating long arrays with a count marker) rather than a full
schema-aware compressor -- a good-enough first pass, not a complete
solution. Code compression strips comments and blank lines only (safe,
reversible in spirit, no risk of breaking syntax) -- it does NOT attempt
AST-aware semantic compression (that's a much larger, separate project,
mirroring what tools like Headroom's CodeCompressor do with a real
parser per language).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum

from .compressor import CompressionResult, DEFAULT_TOKEN_ESTIMATOR, SemanticCompressor


class ContentType(str, Enum):
    JSON = "json"
    CODE = "code"
    PROSE = "prose"


# Cheap code-signal heuristics -- not a real parser, just enough to route
# correctly for common cases (Python/JS/similar C-family syntax).
_CODE_SIGNAL_PATTERNS = [
    r"^\s*(def|class|function|import|from|const|let|var)\s",
    r"[{};]\s*$",
    r"^\s*#include\b",
    r"=>\s*{",
    r":\s*$",  # Python control-flow colons (if/for/while/def/class headers)
    r"^\s*(return|elif|else|except|finally)\b",
]


def detect_content_type(text: str) -> ContentType:
    """
    Cheap, rule-based classification -- no model call, matching this
    project's cost-first philosophy. Order matters: JSON check first
    (most specific/verifiable, via an actual parse attempt), then code
    signals, falling back to prose as the default.

    Code detection combines two independent signals rather than relying
    on punctuation-per-line alone (which under-detects Python -- unlike
    JS/C-family code, most Python lines have no trailing brace/semicolon,
    so an early version of this function that only counted punctuation
    hits misclassified real Python functions as prose):
      1. Keyword/punctuation signal hits (_CODE_SIGNAL_PATTERNS), and
      2. Consistent leading-whitespace indentation across multiple
         lines -- a strong "this is not a prose paragraph" signal on its
         own, since natural-language paragraphs don't indent internal
         lines the way code blocks do.
    Either signal being strong enough on its own can trigger CODE
    classification; this catches Python (weak punctuation signal, strong
    indentation signal) and JS/C-family (strong punctuation signal) alike.
    """
    stripped = text.strip()
    if not stripped:
        return ContentType.PROSE

    if stripped[0] in "{[":
        try:
            json.loads(stripped)
            return ContentType.JSON
        except (json.JSONDecodeError, ValueError):
            pass  # looks JSON-ish but doesn't parse -- fall through

    lines = stripped.splitlines()
    if not lines:
        return ContentType.PROSE

    code_signal_hits = sum(
        1 for line in lines for pattern in _CODE_SIGNAL_PATTERNS if re.search(pattern, line)
    )
    indented_lines = sum(1 for line in lines if line.startswith((" ", "\t")) and line.strip())

    punctuation_signal_strong = code_signal_hits >= max(1, len(lines) // 3)
    indentation_signal_strong = len(lines) >= 3 and indented_lines >= len(lines) // 2

    if punctuation_signal_strong or (code_signal_hits >= 1 and indentation_signal_strong):
        return ContentType.CODE

    return ContentType.PROSE


def compress_json(text: str, *, token_budget: int, max_array_items: int = 5) -> CompressionResult:
    """
    Two-step JSON compression:
      1. Minify (remove insignificant whitespace) -- often a large win on
         its own for pretty-printed JSON, zero information loss.
      2. If still over budget, truncate long arrays to max_array_items
         with a "... N more items" marker, preserving structure/shape
         (the LLM can see the schema and a representative sample) rather
         than dropping the array entirely.

    Falls back to returning the minified text unchanged if parsing
    fails (e.g. detect_content_type misfired) -- never raises on
    malformed input, matching this module's "best effort, don't crash
    the pipeline" stance.
    """
    original_tokens = DEFAULT_TOKEN_ESTIMATOR(text)

    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return CompressionResult(
            original_text=text,
            compressed_text=text,
            original_tokens=original_tokens,
            compressed_tokens=original_tokens,
            retained_sentences=[text],
            dropped_sentences=[],
        )

    minified = json.dumps(parsed, separators=(",", ":"))
    minified_tokens = DEFAULT_TOKEN_ESTIMATOR(minified)

    if minified_tokens <= token_budget:
        return CompressionResult(
            original_text=text,
            compressed_text=minified,
            original_tokens=original_tokens,
            compressed_tokens=minified_tokens,
            retained_sentences=[minified],
            dropped_sentences=[],
        )

    truncated = _truncate_arrays(parsed, max_array_items)
    truncated_text = json.dumps(truncated, separators=(",", ":"))
    truncated_tokens = DEFAULT_TOKEN_ESTIMATOR(truncated_text)

    return CompressionResult(
        original_text=text,
        compressed_text=truncated_text,
        original_tokens=original_tokens,
        compressed_tokens=truncated_tokens,
        retained_sentences=[truncated_text],
        dropped_sentences=[],
    )


def _truncate_arrays(obj, max_items: int):
    if isinstance(obj, list):
        truncated = [_truncate_arrays(item, max_items) for item in obj[:max_items]]
        if len(obj) > max_items:
            truncated.append(f"...{len(obj) - max_items} more items")
        return truncated
    if isinstance(obj, dict):
        return {k: _truncate_arrays(v, max_items) for k, v in obj.items()}
    return obj


_COMMENT_PATTERNS = [
    r"#.*$",           # Python/shell-style
    r"//.*$",          # C-family single-line
]


def compress_code(text: str, *, token_budget: int) -> CompressionResult:
    """
    Strips comments and blank lines only -- deliberately conservative.
    Does NOT reformat, rename, or restructure code, since that risks
    changing meaning or breaking syntax. This is a floor-level win
    (comments/blank lines are pure token waste for an LLM reading code
    to answer a question), not a full code-aware compressor.
    """
    original_tokens = DEFAULT_TOKEN_ESTIMATOR(text)
    lines = text.splitlines()

    cleaned_lines = []
    for line in lines:
        stripped = line
        for pattern in _COMMENT_PATTERNS:
            stripped = re.sub(pattern, "", stripped)
        if stripped.strip():
            cleaned_lines.append(stripped.rstrip())

    compressed_text = "\n".join(cleaned_lines)
    compressed_tokens = DEFAULT_TOKEN_ESTIMATOR(compressed_text)

    return CompressionResult(
        original_text=text,
        compressed_text=compressed_text,
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        retained_sentences=cleaned_lines,
        dropped_sentences=[],
    )


@dataclass
class ContentAwareCompressor:
    """
    Top-level entry point: detects content type, dispatches to the
    matching compressor. prose_compressor defaults to SemanticCompressor
    (this project's existing rule-based sentence compressor) -- pass a
    LLMLinguaCompressor instance instead if you want token-level prose
    compression for this path.
    """

    prose_compressor: SemanticCompressor | None = None

    def __post_init__(self) -> None:
        self._prose_compressor = self.prose_compressor or SemanticCompressor()

    def compress(self, text: str, *, token_budget: int) -> tuple[ContentType, CompressionResult]:
        content_type = detect_content_type(text)

        if content_type == ContentType.JSON:
            result = compress_json(text, token_budget=token_budget)
        elif content_type == ContentType.CODE:
            result = compress_code(text, token_budget=token_budget)
        else:
            result = self._prose_compressor.compress(text, token_budget=token_budget)

        return content_type, result