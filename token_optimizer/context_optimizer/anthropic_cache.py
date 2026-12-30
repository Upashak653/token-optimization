"""
context_optimizer/anthropic_cache.py

Anthropic's prompt caching works differently from Gemini's and deliberately
gets its own module rather than being squeezed into cache_manager.py's
shape:

  - Gemini: create a separate server-side cache OBJECT (client.caches.create),
    reference it by name on later calls. Cache lives independently of any
    single request.
  - Anthropic: mark BREAKPOINTS inside the message/content array itself
    via cache_control. No separate object — the API detects a matching
    prefix against its own recent cache and applies the discount
    automatically. You're annotating WHERE the stable/reusable prefix
    ends, not managing a cache handle's lifecycle.

Because of this, there's no TTL tracking or handle registry needed here
(Anthropic manages cache lifetime server-side, ~5 min default). This
module's job is just: given a set of content blocks, decide where to
place the cache_control breakpoint so the static/reusable portion
(system prompt, tool defs, few-shot examples, large RAG context) is
marked cacheable and the dynamic portion (the actual user turn) isn't.
"""
from __future__                     import annotations
from dataclasses                    import dataclass
from enum                           import Enum
from token_optimizer.core.hashing   import normalize_for_hashing, sha256_fingerprint


# Anthropic requires a minimum token count before caching a block is
# worth it — below this, the cache-write overhead isn't justified.
# (Matches Anthropic's published minimum for Sonnet/Opus-class models;
# verify against current docs if targeting Haiku, which has a different
# minimum.)


MIN_CACHEABLE_TOKENS = 1024

class CacheControlType(str, Enum):
    EPHEMERAL = "ephemeral"

@dataclass
class ContentBlock:
    """
    Minimal shape needed to reason about a message's content array.
    Maps directly to Anthropic's content block dicts — adapt at the call
    site if your actual SDK usage differs (e.g. you're using raw dicts
    already, not this dataclass).
    """
    text: str
    is_static: bool # True = system prompt, tool defs, RAG context, few-shot
    estimated_tokens: int

@dataclass
class CacheAnnotationResult:
    blocks_with_cache_control: list[dict] # ready to drop into the Anthropic messages payload
    breakpoint_index: int | None # which block index got the cache_control marker, if any
    cacheable_tokens: int


def should_mark_cacheable(static_block_tokens: int) -> bool:
    return static_block_tokens >= MIN_CACHEABLE_TOKENS

def annotate_cache_breakpoint(blocks: list[ContentBlock]) -> CacheAnnotationResult:
    """
    Walks the content blocks in order, sums the token count of the
    leading run of `is_static=True` blocks (a prompt's cacheable prefix
    is always the leading contiguous static portion — once you hit a
    dynamic block, everything after can't be part of the same cached
    prefix), and if that leading run meets MIN_CACHEABLE_TOKENS, marks
    the LAST static block in that run with cache_control.

    Anthropic only requires the breakpoint marker on ONE block (the end
    of the cacheable prefix) — it caches everything up to and including
    that block, not each block individually.
    """

    static_run_tokens = 0
    last_static_index: int | None = None

    for i, block in enumerate(blocks):
        if not block.is_static:
            break
        static_run_tokens += block.estimated_tokens
        last_static_index = i

    breakpoint_index: int | None = None

    if last_static_index is not None and should_mark_cacheable(static_run_tokens):
        breakpoint_index = last_static_index

    payload_blocks: list[dict] = []
    for i, block in enumerate(blocks):
        block_dict: dict = {"type": "text", "text": block.text}
        if i == breakpoint_index:
            block_dict["cache_control"] = {"type": CacheControlType.EPHEMERAL.value}

        payload_blocks.append(block_dict)

    return CacheAnnotationResult(
        blocks_with_cache_control=payload_blocks,
        breakpoint_index=breakpoint_index,
        cacheable_tokens=static_run_tokens if breakpoint_index is not None else 0,
    )

def fingerprint_static_prefix(blocks: list[ContentBlock]) -> str:
    """
    Stable fingerprint of the static/cacheable portion, for your own
    telemetry (e.g. tracking whether a given static prefix is being
    reused across calls, independent of what Anthropic's own cache does
    server-side). Same normalize-then-hash pattern as Gemini's
    cache_manager, reusing core.hashing rather than reimplementing it.
    """
    static_text = "".join(b.text for b in blocks if b.is_static)
    return sha256_fingerprint(normalize_for_hashing(static_text))


def extract_cache_usage(anthropic_usage: object) -> dict[str, int]:
    """
    Pulls cache-related fields out of an Anthropic SDK response's
    `.usage` object. Centralized here for the same reason
    telemetry.decorator centralizes Gemini's usage_metadata extraction —
    one place to fix if the SDK's field names change.

    Anthropic's usage object exposes cache_creation_input_tokens (tokens
    written to cache this call) and cache_read_input_tokens (tokens
    served from cache this call) separately from input_tokens.
    """
    return {
        "input_tokens": getattr(anthropic_usage, "input_tokens", 0) or 0,
        "output_tokens": getattr(anthropic_usage, "output_tokens", 0) or 0,
        "cache_creation_tokens": getattr(anthropic_usage, "cache_creation_input_tokens", 0) or 0,
        "cache_read_tokens": getattr(anthropic_usage, "cache_read_input_tokens", 0) or 0,
    }