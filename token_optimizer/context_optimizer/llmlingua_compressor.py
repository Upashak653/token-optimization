"""
context_optimizer/llmlingua_compressor.py

Alternative compression backend using Microsoft's LLMLingua-2, sitting
alongside compressor.py's rule-based SemanticCompressor rather than
replacing it. Same CompressionResult shape on the way out, so callers
(and a future router that picks a compression strategy) can swap between
"cheap rule-based" and "small-model-based" compression without changing
what they do with the result.

Key difference from SemanticCompressor: SemanticCompressor is purely
extractive (keeps/drops whole sentences, using ImportanceScorer's
rule-based signals). LLMLingua-2 is token-level and can compress WITHIN
a sentence (dropping individual low-information words/tokens), using a
small distilled classifier model rather than hand-written rules — this
can achieve higher compression ratios with less quality loss, at the
cost of needing torch/transformers loaded in memory and real (if
small/local) compute per call.

Model loading is lazy, matching every other model-backed module in this
project (reranker.py, cache_manager.py) -- constructing an
LLMLinguaCompressor must not force a model load; only the first
.compress() call does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from token_optimizer.core.config import DEFAULT_LLMLINGUA_MODEL_NAME

from .compressor import CompressionResult, DEFAULT_TOKEN_ESTIMATOR, split_sentences

if TYPE_CHECKING:
    from llmlingua import PromptCompressor as _PromptCompressorType


@dataclass
class LLMLinguaCompressor:
    model_name: str = DEFAULT_LLMLINGUA_MODEL_NAME
    token_counter: Callable[[str], int] = DEFAULT_TOKEN_ESTIMATOR
    device_map: str | None = None  # None = auto-detect (cuda if available, else cpu)

    def __post_init__(self) -> None:
        self._compressor: "_PromptCompressorType | None" = None

    def _resolve_device_map(self) -> str:
        """
        Explicit device_map always wins. Otherwise auto-detect: use CUDA
        if a GPU is actually available, fall back to CPU if not. Without
        this, PromptCompressor's own default can assume CUDA is present
        and crash with "Torch not compiled with CUDA enabled" on a
        CPU-only torch install (this project's current setup) -- letting
        it silently default without checking is what caused that crash.
        """
        if self.device_map is not None:
            return self.device_map
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_compressor(self) -> "_PromptCompressorType":
        if self._compressor is None:
            try:
                from llmlingua import PromptCompressor
            except ImportError as exc:
                raise ImportError(
                    "llmlingua not installed. Run: pip install llmlingua "
                    "(requires torch + transformers, already needed "
                    "elsewhere in this project for the reranker)"
                ) from exc
            self._compressor = PromptCompressor(
                model_name=self.model_name,
                use_llmlingua2=True,
                device_map=self._resolve_device_map(),
            )
        return self._compressor

    def compress(self, text: str, *, token_budget: int) -> CompressionResult:
        """
        Compresses `text` toward token_budget using LLMLingua-2's
        token-level classifier. Mirrors SemanticCompressor.compress()'s
        signature and return type exactly, so it's a drop-in swap at any
        call site already using SemanticCompressor.

        LLMLingua-2 takes a compression RATE (fraction of tokens to
        KEEP), not an absolute token budget, so this method converts:
        rate = token_budget / original_tokens, clamped to [0.05, 1.0]
        (LLMLingua doesn't support requesting less than 5% retention
        reliably, and a rate >= 1.0 means "don't compress" — handled as
        a no-op below, matching SemanticCompressor's same shortcut for
        text that already fits).
        """
        original_tokens = self.token_counter(text)

        if not text or not text.strip():
            return CompressionResult(
                original_text=text,
                compressed_text="",
                original_tokens=original_tokens,
                compressed_tokens=0,
                retained_sentences=[],
                dropped_sentences=[],
            )

        if token_budget <= 0:
            return CompressionResult(
                original_text=text,
                compressed_text="",
                original_tokens=original_tokens,
                compressed_tokens=0,
                retained_sentences=[],
                dropped_sentences=split_sentences(text),
            )

        if original_tokens <= token_budget:
            sentences = split_sentences(text)
            return CompressionResult(
                original_text=text,
                compressed_text=text,
                original_tokens=original_tokens,
                compressed_tokens=original_tokens,
                retained_sentences=sentences,
                dropped_sentences=[],
            )

        rate = max(min(token_budget / original_tokens, 1.0), 0.05)

        compressor = self._load_compressor()
        result = compressor.compress_prompt(text, rate=rate)
        compressed_text = result["compressed_prompt"]
        compressed_tokens = self.token_counter(compressed_text)

        # LLMLingua-2 compresses at the token level, not sentence level,
        # so retained_sentences/dropped_sentences (a SemanticCompressor
        # concept) don't map cleanly here -- a "retained" sentence may
        # have had individual words removed rather than being kept
        # wholesale. Reporting the whole compressed text as a single
        # retained "sentence" is the most honest representation available
        # without re-implementing sentence-boundary tracking through
        # LLMLingua's internals.
        return CompressionResult(
            original_text=text,
            compressed_text=compressed_text,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            retained_sentences=[compressed_text] if compressed_text else [],
            dropped_sentences=[],
        )