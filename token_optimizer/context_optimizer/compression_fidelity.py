"""
context_optimizer/compression_fidelity.py

Measures how much semantic meaning survived compression: embeds both the
original and compressed text, returns their cosine similarity as a
fidelity score. High similarity = the compressed version still means
roughly the same thing; low similarity = compression likely dropped
something semantically important, not just "extra words".

This is deliberately a SEPARATE, opt-in step rather than baked into
compressor.py/llmlingua_compressor.py/content_type_router.py directly --
every existing compressor is dependency-free by default (no embedding
model required to run compression itself), matching this project's
cost-first philosophy. Fidelity scoring is a quality-check LAYER on top,
for callers who've already loaded an embedder anyway (e.g. the API
service, which already has one running for context routing / semantic
cache) and want visibility into compression quality, not a requirement
for compression to work at all.

Honest limitation: cosine similarity between whole-text embeddings is a
coarse signal. It reliably flags GROSS meaning loss (e.g. accidentally
dropping the one sentence with the actual answer) but will NOT reliably
detect subtle factual drift (a wrong date, a swapped name) if the overall
topic and phrasing otherwise look similar -- embeddings capture topical/
semantic similarity, not factual correctness. Use this as a coarse
sanity check / anomaly flag, not a guarantee of accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

from token_optimizer.router.semantic_cache import EmbedFn, cosine_similarity


@dataclass
class FidelityResult:
    similarity_score: float
    is_high_fidelity: bool
    reason: str


def score_compression_fidelity(
    original_text: str,
    compressed_text: str,
    *,
    embed_fn: EmbedFn,
    fidelity_threshold: float = 0.7,
) -> FidelityResult:
    """
    Embeds both texts and returns their cosine similarity as a fidelity
    score, plus a threshold-based flag. Empty compressed_text (e.g. a
    token_budget of 0 dropped everything) trivially scores 0.0 -- no
    embedding call needed, and it's meaningfully correct: nothing was
    preserved, so fidelity is zero, not "undefined".
    """
    if not compressed_text.strip():
        return FidelityResult(
            similarity_score=0.0,
            is_high_fidelity=False,
            reason="compressed text is empty -- nothing was preserved",
        )

    if not original_text.strip():
        # Degenerate case: nothing to compare against. Treat as trivially
        # high-fidelity rather than raising, since there's no meaning to
        # have lost.
        return FidelityResult(
            similarity_score=1.0,
            is_high_fidelity=True,
            reason="original text was empty -- nothing to compare",
        )

    original_embedding = embed_fn(original_text)
    compressed_embedding = embed_fn(compressed_text)
    similarity = cosine_similarity(original_embedding, compressed_embedding)

    is_high_fidelity = similarity >= fidelity_threshold

    if is_high_fidelity:
        reason = (
            f"compressed text preserves meaning well (similarity "
            f"{similarity:.2f} >= threshold {fidelity_threshold:.2f})"
        )
    else:
        reason = (
            f"compressed text may have lost significant meaning "
            f"(similarity {similarity:.2f} < threshold {fidelity_threshold:.2f}) "
            f"-- consider a higher token_budget or a different compression backend; "
            f"note this is a coarse topical-similarity check, not a "
            f"factual-accuracy guarantee (see module docstring)"
        )

    return FidelityResult(
        similarity_score=similarity,
        is_high_fidelity=is_high_fidelity,
        reason=reason,
    )