"""
api/main.py

FastAPI service exposing EVERY token_optimizer module as its own REST
endpoint, plus the combined /v1/optimize pipeline. Heavy models
(reranker, embedder, optionally LLMLingua) load once at startup and are
shared across all requests.

Two modules take an injected Python function as a parameter
(context_router's embed_fn, semantic_cache's embed_fn, history_compressor's
summarize_fn) -- HTTP can't pass a function, so this service provides a
real, shared implementation for each:

  - embed_fn: sentence-transformers/all-MiniLM-L6-v2, loaded once at
    startup, used for both /v1/context-route and /v1/semantic-cache/*.
  - summarize_fn: reuses SemanticCompressor to condense older turns down
    to a target size -- no LLM call needed, consistent with this
    project's "cheap deterministic method first" philosophy.

Run: uvicorn api.main:app --reload
"""

from __future__ import annotations

import time
import json
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, BackgroundTasks
from starlette.middleware.base import BaseHTTPMiddleware
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from token_optimizer.context_optimizer.anthropic_cache import (
    ContentBlock,
    annotate_cache_breakpoint,
    extract_cache_usage,
    fingerprint_static_prefix,
)
from token_optimizer.context_optimizer.cache_manager import (
    MIN_CACHEABLE_TOKENS,
    CacheLifecycleManager,
)
from token_optimizer.context_optimizer.compressor import SemanticCompressor
from token_optimizer.context_optimizer.context_router import ContextRouter
from token_optimizer.context_optimizer.deduplicator import Chunk, deduplicate_chunks
from token_optimizer.context_optimizer.history_compressor import Turn, condense_history
from token_optimizer.context_optimizer.importance_scorer import ImportanceScorer
from token_optimizer.context_optimizer.prompt_guard import PromptGuard
from token_optimizer.context_optimizer.rag_budgeter import (
    BudgetedChunk,
    adaptive_tier_budget,
    apply_importance_weighting,
    estimate_tokens,
    pack_by_budget,
)
from token_optimizer.context_optimizer.anthropic_ttl_recommender import (
    CacheTTLTier,
    recommend_cache_ttl,
)
from token_optimizer.router.persistent_semantic_cache import PersistentSemanticCache
from token_optimizer.context_optimizer.persistent_cache_manager import PersistentCacheLifecycleManager
from token_optimizer.router.sla_budget_router import calculate_sla_budget
from token_optimizer.telemetry.pricing import PricingNotFoundError
from token_optimizer.context_optimizer.reranker import CrossEncoderReranker
from token_optimizer.context_optimizer.retrieval_confidence import assess_retrieval_confidence
from token_optimizer.context_optimizer.reversible_compressor import ReversibleCompressor
from token_optimizer.context_optimizer.compression_fidelity import score_compression_fidelity
from token_optimizer.context_optimizer.content_type_router import ContentAwareCompressor
from token_optimizer.router.complexity_classifier import classify_complexity
from token_optimizer.router.escalation_policy import EscalationPolicy
from token_optimizer.router.semantic_cache import SemanticCache
from token_optimizer.telemetry.dashboard import summarize, summarize_by_endpoint, summarize_by_model
from token_optimizer.telemetry.sink import SQLiteMetricsSink
from token_optimizer.telemetry.pricing import get_rate_card, PricingNotFoundError
from token_optimizer.telemetry.models import PricingTier
from token_optimizer.context_optimizer.toon_compressor import compress_json_toon, is_toon_eligible, _normalize_and_unescape
from token_optimizer.context_optimizer.pii_redactor import PIIRedactor
from token_optimizer.context_optimizer.fact_preservation_checker import check_fact_preservation
from token_optimizer.context_optimizer.context_pruning_pipeline import prune_low_density_chunks
from token_optimizer.context_optimizer.prompt_guard import PromptGuard
from token_optimizer.context_optimizer.output_guard import OutputGuard


_state: dict = {}


class _RealEmbedder:
    """Lazy-loaded sentence-transformers embedder shared by every
    endpoint that needs an embed_fn (context routing, semantic cache).
    Lazy so importing/starting this service doesn't force a download
    until the first request that actually needs it."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self._model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def __call__(self, text: str) -> list[float]:
        model = self._load()
        return model.encode(text).tolist()


@asynccontextmanager
async def lifespan(app: FastAPI):
    _state["reranker"] = CrossEncoderReranker()
    _state["model_semaphore"] = threading.Semaphore(2)
    _state["compressor"] = SemanticCompressor()
    _state["importance_scorer"] = ImportanceScorer()
    _state["embedder"] = _RealEmbedder()
    _state["pii_redactor"] = PIIRedactor()
    _state["prompt_guard"] = PromptGuard()
    _state["sink"] = SQLiteMetricsSink(db_path="token_optimizer_service.db")
    _state["semantic_cache"] = PersistentSemanticCache(embed_fn=_state["embedder"], db_path="semantic_cache.db", similarity_threshold=0.85)
    _state["gemini_cache_manager"] =PersistentCacheLifecycleManager(db_path="gemini_cache_manager.db")
    _state["reversible_compressor"] = ReversibleCompressor()
    _state["content_aware_compressor"] = ContentAwareCompressor()
    _state["prompt_guard"] = PromptGuard()
    _state["output_guard"] = OutputGuard()
    yield
    _state.clear()


app = FastAPI(title="token_optimizer service", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChunkIn(BaseModel):
    chunk_id: str
    text: str
    relevance_score: float = 0.5


@app.get("/v1/health")
def health() -> dict:
    return {"status": "ok"}


# --- Deduplication ---------------------------------------------------------

class DedupeChunkInput(BaseModel):
    chunk_id: str
    text: str
    score: float = 0.0


class DedupeRequest(BaseModel):
    chunks: list[DedupeChunkInput]
    near_dup_threshold_bits: int = 10


class DedupeResponse(BaseModel):
    deduped_chunks: list[DedupeChunkInput]
    exact_duplicates_removed: int
    near_duplicates_removed: int
    tokens_saved: int

@app.post("/v1/dedupe", response_model=DedupeResponse)
def dedupe_endpoint(req: DedupeRequest) -> DedupeResponse:
    # 1. Sanitize empty/whitespace-only input chunks
    valid_inputs = [c for c in req.chunks if c.text and c.text.strip()]
    if not valid_inputs:
        return DedupeResponse(
            deduped_chunks=[],
            exact_duplicates_removed=0,
            near_duplicates_removed=0,
            tokens_saved=0,
        )

    # 2. Map Pydantic input models to deduplicator Chunk domain dataclasses
    domain_chunks = [
        Chunk(chunk_id=c.chunk_id, text=c.text, score=c.score)
        for c in valid_inputs
    ]

    # 3. Execute SHA-256 + SimHash deduplication pipeline
    result = deduplicate_chunks(
        domain_chunks,
        near_dup_threshold_bits=req.near_dup_threshold_bits,
    )

    # 4. Map kept chunks and metadata back to response schema
    return DedupeResponse(
        deduped_chunks=[
            DedupeChunkInput(chunk_id=c.chunk_id, text=c.text, score=c.score)
            for c in result.kept
        ],
        exact_duplicates_removed=result.exact_duplicates_removed,
        near_duplicates_removed=result.near_duplicates_removed,
        tokens_saved=result.tokens_estimate_saved,
    )
# --- TOON ---------------------------------------------------------------
class ToonCompressRequest(BaseModel):
    text: str
    token_budget: int


class ToonCompressResponse(BaseModel):
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio_pct: float
    used_toon_encoding: bool


@app.post("/v1/compress/toon", response_model=ToonCompressResponse)
def compress_toon(req: ToonCompressRequest) -> ToonCompressResponse:
    import json as _json
    used_toon = False
    result = compress_json_toon(req.text, token_budget=req.token_budget)
    try:
        raw_parsed = _json.loads(req.text)
        parsed = _normalize_and_unescape(raw_parsed)
        used_toon = is_toon_eligible(parsed) and (result.compressed_tokens < result.original_tokens)
    except (ValueError, TypeError, _json.JSONDecodeError):
        toon_eligible = False

    result = compress_json_toon(req.text, token_budget=req.token_budget)
    return ToonCompressResponse(
        compressed_text=result.compressed_text,
        original_tokens=result.original_tokens,
        compressed_tokens=result.compressed_tokens,
        tokens_saved=result.tokens_saved,
        compression_ratio_pct=result.compression_ratio_pct,
        used_toon_encoding=used_toon,
    )
# --- PIIRedactor ---------------------------------------------------------------
class PIIRedactRequest(BaseModel):
    text: str

class PIIRedactResponse(BaseModel):
    redacted_text: str
    redaction_id: str
    entity_counts: dict[str, int]

class PIIRestoreRequest(BaseModel):
    text: str
    redaction_id: str


class PIIRestoreResponse(BaseModel):
    restored_text: str | None

@app.post("/v1/pii/redact", response_model=PIIRedactResponse)
def pii_redact(req: PIIRedactRequest) ->PIIRedactResponse:
    redactor: PIIRedactor = _state["pii_redactor"]
    result = redactor.redact(req.text)
    return PIIRedactResponse(
        redacted_text=result.redacted_text,
        redaction_id=result.redaction_id,
        entity_counts=result.entity_counts,
    )

@app.post("/v1/pii/restore", response_model=PIIRestoreResponse)
def pii_restore(req: PIIRestoreRequest) -> PIIRestoreResponse:
    redactor: PIIRedactor = _state["pii_redactor"]
    restored = redactor.restore(req.text, req.redaction_id)
    return PIIRestoreResponse(restored_text=restored)


# --- Security guards (llm-guard: prompt injection, secrets, PII leakage, banned substrings) ---

class GuardScanRequest(BaseModel):
    text: str


class GuardScanResponse(BaseModel):
    is_safe: bool
    sanitized_text: str
    triggered_scanners: list[str]
    injection_scanner_available: bool


@app.post("/v1/guard/scan", response_model=GuardScanResponse)
def guard_scan(req: GuardScanRequest) -> GuardScanResponse:
    guard: PromptGuard = _state["prompt_guard"]
    result = guard.scan(req.text)
    return GuardScanResponse(
        is_safe=result.is_safe,
        sanitized_text=result.sanitized_text,
        triggered_scanners=result.triggered_scanners,
        injection_scanner_available=result.injection_scanner_available,
    )


class OutputGuardScanRequest(BaseModel):
    prompt: str
    output: str


class OutputGuardScanResponse(BaseModel):
    is_safe: bool
    sanitized_output: str
    triggered_scanners: list[str]
    sensitive_scanner_available: bool
    malicious_urls_scanner_available: bool


@app.post("/v1/guard/scan-output", response_model=OutputGuardScanResponse)
def guard_scan_output(req: OutputGuardScanRequest) -> OutputGuardScanResponse:
    guard: OutputGuard = _state["output_guard"]
    result = guard.scan(req.prompt, req.output)
    return OutputGuardScanResponse(
        is_safe=result.is_safe,
        sanitized_output=result.sanitized_output,
        triggered_scanners=result.triggered_scanners,
        sensitive_scanner_available=result.sensitive_scanner_available,
        malicious_urls_scanner_available=result.malicious_urls_scanner_available,
    )


# --- Reranking ---------------------------------------------------------------

class RerankCandidate(BaseModel):
    chunk_id: str
    text: str
    score: float = 0.0


class RerankRequest(BaseModel):
    query: str
    chunks: list[RerankCandidate]
    top_k: int | None = None
    density_weight: float = 0.35


class RerankedChunkOut(BaseModel):
    chunk_id: str
    text: str
    rerank_score: float


class RerankResponse(BaseModel):
    results: list[RerankedChunkOut]

@app.post("/v1/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest) -> RerankResponse:

    reranker: CrossEncoderReranker = _state["reranker"]

    # 1. Access c.score (matching RerankCandidate model definition)
    candidates = [(c.chunk_id, c.text, c.score) for c in req.chunks]

    with _state["model_semaphore"]:

        # 2. Forward density_weight to activate Factual Density boosting
        results = reranker.rerank(req.query, candidates, top_k=req.top_k,density_weight=req.density_weight)

    return RerankResponse(
        results=[
            RerankedChunkOut(chunk_id=r.chunk_id, text=r.text, rerank_score=r.rerank_score)
            for r in results
        ]
    )

# --- Importance scoring -------------------------------------------------------
class GuardScanRequest(BaseModel):
    text: str

class GuardScanResponse(BaseModel):
    is_safe: bool
    sanitized_text: str
    triggered_scanners: list[str]
    injection_scanner_available: bool

@app.post("/v1/guard/scan", response_model=GuardScanResponse)
def guard_scan(req: GuardScanRequest) -> GuardScanResponse:
    guard: PromptGuard = _state["prompt_guard"]
    result = guard.scan(req.text)
    return GuardScanResponse(
        is_safe=result.is_safe,
        sanitized_text=result.sanitized_text,
        triggered_scanners=result.triggered_scanners,
        injection_scanner_available=result.injection_scanner_available,
    )

# --- Importance scoring -------------------------------------------------------
class SLABudgetRequest(BaseModel):
    raw_token_count: int
    max_cost_usd: float
    preferred_model: str = "gemini-2.5-pro"
    fallback_model: str = "gemini-2.5-flash"


class SLABudgetResponse(BaseModel):
    routed_model: str
    requires_compression: bool
    target_compression_ratio: float
    estimated_cost_usd: float
    reason: str


@app.post("/v1/routing/sla-budget", response_model=SLABudgetResponse)
def sla_budget(req: SLABudgetRequest) -> SLABudgetResponse:
    try:
        result = calculate_sla_budget(
            raw_token_count=req.raw_token_count,
            max_cost_usd=req.max_cost_usd,
            preferred_model=req.preferred_model,
            fallback_model=req.fallback_model,
        )
    except PricingNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return SLABudgetResponse(
        routed_model=result.routed_model,
        requires_compression=result.requires_compression,
        target_compression_ratio=result.target_compression_ratio,
        estimated_cost_usd=result.estimated_cost_usd,
        reason=result.reason,
    )

# --- Anthropic_TTL ---------------------------------------------------------------

class TTLRecommendationRequest(BaseModel):
    session_duration_minutes: float
    expected_call_count: int
    base_input_cost_per_call: float = 1.0


class TTLRecommendationResponse(BaseModel):
    recommended_tier: str
    estimated_cost_5min: float
    estimated_cost_1hour: float
    reason: str


@app.post("/v1/cache/anthropic/ttl-recommendation", response_model=TTLRecommendationResponse)
def anthropic_ttl_recommendation(req: TTLRecommendationRequest) -> TTLRecommendationResponse:
    result = recommend_cache_ttl(
        session_duration_minutes=req.session_duration_minutes,
        expected_call_count=req.expected_call_count,
        base_input_cost_per_call=req.base_input_cost_per_call,
    )
    return TTLRecommendationResponse(
        recommended_tier=result.recommended_tier.value,
        estimated_cost_5min=result.estimated_cost_5min,
        estimated_cost_1hour=result.estimated_cost_1hour,
        reason=result.reason,
    )

# --- Importance scoring -------------------------------------------------------

class ImportanceRequest(BaseModel):
    sentences: list[str]


class ImportanceScoreOut(BaseModel):
    sentence: str
    score: float


class ImportanceResponse(BaseModel):
    results: list[ImportanceScoreOut]


@app.post("/v1/importance", response_model=ImportanceResponse)
def importance(req: ImportanceRequest) -> ImportanceResponse:
    scorer: ImportanceScorer = _state["importance_scorer"]
    results = scorer.score_batch(req.sentences)
    return ImportanceResponse(
        results=[ImportanceScoreOut(sentence=r.sentence, score=r.score) for r in results]
    )


# --- Compression (rule-based or LLMLingua) ------------------------------------

class CompressRequest(BaseModel):
    text: str
    token_budget: int
    backend: Literal["rule_based", "llmlingua"] = "rule_based"
    include_fidelity: bool = True


class CompressResponse(BaseModel):
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio_pct: float
    fidelity_score: float | None = None
    fidelity_reason: str | None = None
    fact_preservation_rate: float | None = None
    missing_facts: list[str] | None = None


@app.post("/v1/compress", response_model=CompressResponse)
def compress(req: CompressRequest) -> CompressResponse:
    if req.backend == "rule_based":
        compressor: SemanticCompressor = _state["compressor"]
        result = compressor.compress(req.text, token_budget=req.token_budget)
    else:
        if "llmlingua_compressor" not in _state:
            from token_optimizer.context_optimizer.llmlingua_compressor import (
                LLMLinguaCompressor,
            )

            _state["llmlingua_compressor"] = LLMLinguaCompressor()
        result = _state["llmlingua_compressor"].compress(req.text, token_budget=req.token_budget)

    fidelity_score = None
    fidelity_reason = None
    if req.include_fidelity:
        # Fidelity check runs AFTER compression, using whichever backend
        # just ran -- same embedder already loaded for context routing /
        # semantic cache, no extra model to load. include_fidelity=False
        # lets callers skip the embedding call for latency-sensitive uses.
        fidelity = score_compression_fidelity(
            req.text, result.compressed_text, embed_fn=_state["embedder"]
        )
        fidelity_score = fidelity.similarity_score
        fidelity_reason = fidelity.reason

    fact_result = None
    if req.include_fidelity:  # reuse the same flag -- both are "extra checks"
        fact_result = check_fact_preservation(req.text, result.compressed_text)

    return CompressResponse(
        compressed_text=result.compressed_text,
        original_tokens=result.original_tokens,
        compressed_tokens=result.compressed_tokens,
        tokens_saved=result.tokens_saved,
        compression_ratio_pct=result.compression_ratio_pct,
        fidelity_score=fidelity_score,
        fidelity_reason=fidelity_reason,
        fact_preservation_rate=fact_result.preservation_rate if fact_result else None,
        missing_facts=[f.value for f in fact_result.missing_facts] if fact_result else None,
    )


# --- Token budget packing ---------------------------------------------------

class PackRequest(BaseModel):
    chunks: list[ChunkIn]
    token_budget: int
    apply_importance: bool = True
    min_relevance_percentile: float | None = 0.5


class PackResponse(BaseModel):
    packed_chunk_ids: list[str]
    excluded_chunk_ids: list[str]
    total_tokens_used: int
    budget_utilization_pct: float


@app.post("/v1/pack", response_model=PackResponse)
def pack(req: PackRequest) -> PackResponse:
    raw = [(c.chunk_id, c.text, c.relevance_score) for c in req.chunks]
    budgeted = estimate_tokens(raw)
    if req.apply_importance:
        budgeted = apply_importance_weighting(budgeted)
    result = pack_by_budget(
        budgeted,
        token_budget=req.token_budget,
        min_relevance_percentile=req.min_relevance_percentile,
    )
    return PackResponse(
        packed_chunk_ids=[c.chunk_id for c in result.packed],
        excluded_chunk_ids=[c.chunk_id for c in result.excluded],
        total_tokens_used=result.total_tokens_used,
        budget_utilization_pct=result.budget_utilization_pct,
    )


# --- Context routing ---------------------------------------------------------

class ContextRouteRequest(BaseModel):
    query: str
    chunks: list[ChunkIn]
    density_threshold: float = 0.6
    spread_threshold: float = 0.35


class ContextRouteResponse(BaseModel):
    should_prune: bool
    mean_relevance: float
    relevance_spread: float
    reason: str


@app.post("/v1/context-route", response_model=ContextRouteResponse)
def context_route(req: ContextRouteRequest) -> ContextRouteResponse:
    router = ContextRouter(
        embed_fn=_state["embedder"],
        density_threshold=req.density_threshold,
        spread_threshold=req.spread_threshold,
    )
    with _state['model_semaphore']:
        decision = router.route(req.query, [(c.chunk_id, c.text) for c in req.chunks])
    return ContextRouteResponse(
        should_prune=decision.should_prune,
        mean_relevance=decision.mean_relevance,
        relevance_spread=decision.relevance_spread,
        reason=decision.reason,
    )


# --- Retrieval self-consistency (agreement among top-K results) --------------

class RetrievalConfidenceRequest(BaseModel):
    chunks: list[ChunkIn]
    confidence_threshold: float = 0.75


class RetrievalConfidenceResponse(BaseModel):
    mean_similarity_to_centroid: float
    is_confident: bool
    reason: str


@app.post("/v1/retrieval-confidence", response_model=RetrievalConfidenceResponse)
def retrieval_confidence(req: RetrievalConfidenceRequest) -> RetrievalConfidenceResponse:
    result = assess_retrieval_confidence(
        [(c.chunk_id, c.text) for c in req.chunks],
        embed_fn=_state["embedder"],
        confidence_threshold=req.confidence_threshold,
    )
    return RetrievalConfidenceResponse(
        mean_similarity_to_centroid=result.mean_similarity_to_centroid,
        is_confident=result.is_confident,
        reason=result.reason,
    )


# --- Semantic cache ---------------------------------------------------------

class SemanticCacheGetRequest(BaseModel):
    query: str


class SemanticCacheGetResponse(BaseModel):
    hit: bool
    response_text: str | None = None


class SemanticCachePutRequest(BaseModel):
    query: str
    response_text: str
    ttl_seconds: float | None = None


@app.post("/v1/semantic-cache/get", response_model=SemanticCacheGetResponse)
def semantic_cache_get(req: SemanticCacheGetRequest) -> SemanticCacheGetResponse:
    cache: SemanticCache = _state["semantic_cache"]
    result = cache.get(req.query)
    return SemanticCacheGetResponse(hit=result is not None, response_text=result)


@app.post("/v1/semantic-cache/put")
def semantic_cache_put(req: SemanticCachePutRequest) -> dict:
    cache: SemanticCache = _state["semantic_cache"]
    cache.put(req.query, req.response_text, ttl_seconds=req.ttl_seconds)
    return {"status": "stored", "stats": cache.stats()}


@app.get("/v1/semantic-cache/stats")
def semantic_cache_stats() -> dict:
    cache: SemanticCache = _state["semantic_cache"]
    return cache.stats()


# --- Complexity classification / model routing --------------------------------

class ComplexityRequest(BaseModel):
    query: str
    context_token_count: int = 0


class ComplexityResponse(BaseModel):
    tier: str
    recommended_model: str
    reason: str


@app.post("/v1/complexity", response_model=ComplexityResponse)
def complexity(req: ComplexityRequest) -> ComplexityResponse:
    decision = classify_complexity(req.query, context_token_count=req.context_token_count)
    return ComplexityResponse(
        tier=decision.tier.value,
        recommended_model=decision.recommended_model,
        reason=decision.reason,
    )


# --- Escalation policy -------------------------------------------------------

class EscalationRequest(BaseModel):
    attempt: int
    max_attempts: int = 4
    backoff_base_seconds: float = 1.0
    fallback_model: str | None = None


class EscalationResponse(BaseModel):
    action: str
    detail: str
    should_continue: bool


@app.post("/v1/escalation/next-step", response_model=EscalationResponse)
def escalation_next_step(req: EscalationRequest) -> EscalationResponse:
    policy = EscalationPolicy(
        max_attempts=req.max_attempts,
        backoff_base_seconds=req.backoff_base_seconds,
        fallback_model=req.fallback_model,
    )
    try:
        step = policy.next_step(req.attempt)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return EscalationResponse(
        action=step.action.value,
        detail=step.detail,
        should_continue=policy.should_continue(req.attempt),
    )


# --- History compression ---------------------------------------------------

class TurnIn(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    token_count: int = 0


class HistoryCondenseRequest(BaseModel):
    turns: list[TurnIn]
    keep_recent: int = 6
    condense_threshold_tokens: int = 3000
    summary_target_tokens: int | None = None
    summary_target_ratio: float = 0.4


class HistoryCondenseResponse(BaseModel):
    summary_text: str | None
    recent_turn_count: int
    turns_condensed: int
    tokens_before: int
    tokens_after: int
    tokens_saved: int


def _make_summarize_fn(target_tokens: int):
    """summarize_fn backed by SemanticCompressor -- no LLM call, joins
    older turns' text and compresses toward target_tokens.

    Bug found via data-driven testing: a FIXED target_tokens default (200)
    silently produced NEGATIVE compression on short conversations --
    if the older turns combined were already smaller than the target
    (e.g. ~111 tokens vs a 200-token target), SemanticCompressor's
    "already fits, don't touch it" shortcut returned the full original
    text UNCOMPRESSED, and the "[Conversation summary of N earlier
    turns]:" prefix wrapping it then added tokens on top -- net result:
    compression that did nothing plus overhead, strictly worse than not
    summarizing at all. Fixed at the call site (history_condense) by
    computing target_tokens as a ratio of the ACTUAL combined older-turn
    size, so it always forces genuine compression regardless of how
    long or short the conversation happens to be, rather than
    relying on a fixed constant that only worked by coincidence on
    longer conversations.
    """

    def _summarize(turns: list[Turn]) -> str:
        compressor: SemanticCompressor = _state["compressor"]
        combined = " ".join(t.content for t in turns)
        result = compressor.compress(combined, token_budget=target_tokens)
        return result.compressed_text

    return _summarize


@app.post("/v1/history/condense", response_model=HistoryCondenseResponse)
def history_condense(req: HistoryCondenseRequest) -> HistoryCondenseResponse:
    turns = [Turn(role=t.role, content=t.content, token_count=t.token_count) for t in req.turns]

    if req.summary_target_tokens is not None:
        target_tokens = req.summary_target_tokens
    else:
        # Auto-compute: a ratio of the ACTUAL older-turn content size,
        # not a fixed constant -- guarantees real compression regardless
        # of conversation length. Never below 20 tokens (a floor so an
        # extremely short history doesn't get compressed to nothing).
        keep_recent = req.keep_recent if req.keep_recent > 0 else 0
        older_turns = turns[:-keep_recent] if keep_recent > 0 else turns
        older_tokens_estimate = sum(
            t.token_count or max(len(t.content) // 4, 1) for t in older_turns
        )
        target_tokens = max(int(older_tokens_estimate * req.summary_target_ratio), 20)

    result = condense_history(
        turns,
        keep_recent=req.keep_recent,
        condense_threshold_tokens=req.condense_threshold_tokens,
        summarize_fn=_make_summarize_fn(target_tokens),
    )
    return HistoryCondenseResponse(
        summary_text=result.summary_turn.content if result.summary_turn else None,
        recent_turn_count=len(result.recent_turns),
        turns_condensed=result.turns_condensed,
        tokens_before=result.tokens_before,
        tokens_after=result.tokens_after,
        tokens_saved=result.tokens_saved,
    )


# --- Gemini context caching (decision + bookkeeping layer) --------------------

class GeminiShouldCacheRequest(BaseModel):
    token_count: int


class GeminiShouldCacheResponse(BaseModel):
    should_cache: bool
    minimum_required_tokens: int


@app.post("/v1/cache/gemini/should-cache", response_model=GeminiShouldCacheResponse)
def gemini_should_cache(req: GeminiShouldCacheRequest) -> GeminiShouldCacheResponse:
    manager: CacheLifecycleManager = _state["gemini_cache_manager"]
    return GeminiShouldCacheResponse(
        should_cache=manager.should_cache(req.token_count),
        minimum_required_tokens=MIN_CACHEABLE_TOKENS,
    )


# --- Anthropic prompt caching (breakpoint annotation) --------------------------

class ContentBlockIn(BaseModel):
    text: str
    is_static: bool
    estimated_tokens: int


class AnthropicAnnotateRequest(BaseModel):
    blocks: list[ContentBlockIn]


class AnthropicAnnotateResponse(BaseModel):
    breakpoint_index: int | None
    cacheable_tokens: int
    static_prefix_fingerprint: str


@app.post("/v1/cache/anthropic/annotate", response_model=AnthropicAnnotateResponse)
def anthropic_annotate(req: AnthropicAnnotateRequest) -> AnthropicAnnotateResponse:
    blocks = [
        ContentBlock(text=b.text, is_static=b.is_static, estimated_tokens=b.estimated_tokens)
        for b in req.blocks
    ]
    result = annotate_cache_breakpoint(blocks)
    return AnthropicAnnotateResponse(
        breakpoint_index=result.breakpoint_index,
        cacheable_tokens=result.cacheable_tokens,
        static_prefix_fingerprint=fingerprint_static_prefix(blocks),
    )


class AnthropicUsageIn(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


@app.post("/v1/cache/anthropic/extract-usage")
def anthropic_extract_usage(req: AnthropicUsageIn) -> dict:
    # extract_cache_usage expects an object with these attrs (normally
    # the raw Anthropic SDK response's .usage) -- req itself already has
    # them as attributes, so it can be passed straight through.
    return extract_cache_usage(req)


# --- Gemini cache: full lifecycle (register / get / evict / sweep) ------------

class GeminiFingerprintRequest(BaseModel):
    context_text: str


class GeminiFingerprintResponse(BaseModel):
    cache_key: str


@app.post("/v1/cache/gemini/fingerprint", response_model=GeminiFingerprintResponse)
def gemini_fingerprint(req: GeminiFingerprintRequest) -> GeminiFingerprintResponse:
    return GeminiFingerprintResponse(cache_key=PersistentCacheLifecycleManager.fingerprint_context(req.context_text))


class GeminiRegisterRequest(BaseModel):
    cache_key: str
    provider_cache_name: str
    token_count: int
    ttl_minutes: int = 60


class GeminiHandleOut(BaseModel):
    cache_key: str
    provider_cache_name: str | None
    token_count: int
    ttl_minutes: int
    is_active: bool
    is_expired: bool


@app.post("/v1/cache/gemini/register", response_model=GeminiHandleOut)
def gemini_register(req: GeminiRegisterRequest) -> GeminiHandleOut:
    manager: CacheLifecycleManager = _state["gemini_cache_manager"]
    handle = manager.register(
        req.cache_key, req.provider_cache_name, req.token_count, ttl_minutes=req.ttl_minutes
    )
    return GeminiHandleOut(
        cache_key=handle.cache_key,
        provider_cache_name=handle.provider_cache_name,
        token_count=handle.token_count,
        ttl_minutes=handle.ttl_minutes,
        is_active=handle.is_active,
        is_expired=handle.is_expired,
    )


@app.get("/v1/cache/gemini/handle/{cache_key}")
def gemini_get_handle(cache_key: str) -> GeminiHandleOut | dict:
    manager: CacheLifecycleManager = _state["gemini_cache_manager"]
    handle = manager.get_active_handle(cache_key)
    if handle is None:
        return {"active": False}
    return GeminiHandleOut(
        cache_key=handle.cache_key,
        provider_cache_name=handle.provider_cache_name,
        token_count=handle.token_count,
        ttl_minutes=handle.ttl_minutes,
        is_active=handle.is_active,
        is_expired=handle.is_expired,
    )


@app.delete("/v1/cache/gemini/handle/{cache_key}")
def gemini_evict(cache_key: str) -> dict:
    manager: CacheLifecycleManager = _state["gemini_cache_manager"]
    manager.evict(cache_key)
    return {"status": "evicted", "cache_key": cache_key}


@app.post("/v1/cache/gemini/sweep-expired")
def gemini_sweep() -> dict:
    manager: CacheLifecycleManager = _state["gemini_cache_manager"]
    removed = manager.sweep_expired()
    return {"removed_count": removed}


# --- Tiered budget packing (critical / relevant / optional) -------------------

class TieredChunkIn(BaseModel):
    chunk_id: str
    text: str
    relevance_score: float = 0.5


class TieredPackRequest(BaseModel):
    critical: list[TieredChunkIn] = []
    relevant: list[TieredChunkIn] = []
    optional: list[TieredChunkIn] = []
    total_budget: int


class TieredPackResponse(BaseModel):
    packed_chunk_ids: list[str]
    excluded_chunk_ids: list[str]
    total_tokens_used: int
    budget_utilization_pct: float


def _to_budgeted(chunks: list[TieredChunkIn]) -> list[BudgetedChunk]:
    raw = [(c.chunk_id, c.text, c.relevance_score) for c in chunks]
    return estimate_tokens(raw)


@app.post("/v1/pack/tiered", response_model=TieredPackResponse)
def pack_tiered(req: TieredPackRequest) -> TieredPackResponse:
    result = adaptive_tier_budget(
        _to_budgeted(req.critical),
        _to_budgeted(req.relevant),
        _to_budgeted(req.optional),
        total_budget=req.total_budget,
    )
    return TieredPackResponse(
        packed_chunk_ids=[c.chunk_id for c in result.packed],
        excluded_chunk_ids=[c.chunk_id for c in result.excluded],
        total_tokens_used=result.total_tokens_used,
        budget_utilization_pct=result.budget_utilization_pct,
    )


# --- Single-sentence importance score (vs. /v1/importance's batch) ------------

class ImportanceSingleRequest(BaseModel):
    sentence: str
    index: int = 0
    total: int = 1


class ImportanceSingleResponse(BaseModel):
    sentence: str
    score: float
    numeric_entity_score: float
    named_entity_score: float
    quoted_statement_score: float
    boilerplate_penalty: float
    position_score: float


@app.post("/v1/importance/single", response_model=ImportanceSingleResponse)
def importance_single(req: ImportanceSingleRequest) -> ImportanceSingleResponse:
    scorer: ImportanceScorer = _state["importance_scorer"]
    result = scorer.score(req.sentence, index=req.index, total=req.total)
    return ImportanceSingleResponse(
        sentence=result.sentence,
        score=result.score,
        numeric_entity_score=result.breakdown.numeric_entity_score,
        named_entity_score=result.breakdown.named_entity_score,
        quoted_statement_score=result.breakdown.quoted_statement_score,
        boilerplate_penalty=result.breakdown.boilerplate_penalty,
        position_score=result.breakdown.position_score,
    )


# --- Escalation policy: backoff delay lookup -----------------------------------

class BackoffDelayRequest(BaseModel):
    attempt: int
    backoff_base_seconds: float = 1.0


class BackoffDelayResponse(BaseModel):
    delay_seconds: float


@app.post("/v1/escalation/backoff-delay", response_model=BackoffDelayResponse)
def escalation_backoff_delay(req: BackoffDelayRequest) -> BackoffDelayResponse:
    policy = EscalationPolicy(backoff_base_seconds=req.backoff_base_seconds)
    return BackoffDelayResponse(delay_seconds=policy.backoff_delay(req.attempt))


# --- Telemetry breakdowns (by model / by endpoint) -----------------------------

@app.get("/v1/usage/by-model")
def usage_by_model() -> dict:
    sink: SQLiteMetricsSink = _state["sink"]
    records = sink.read_all()
    grouped = summarize_by_model(records)
    return {
        model: {
            "total_requests": s.total_requests,
            "total_input_tokens": s.total_input_tokens,
            "total_output_tokens": s.total_output_tokens,
            "total_cost_usd": s.total_cost_usd,
            "total_savings_usd": s.total_savings_usd,
            "cache_hit_rate": s.cache_hit_rate,
        }
        for model, s in grouped.items()
    }


@app.get("/v1/usage/by-endpoint")
def usage_by_endpoint() -> dict:
    sink: SQLiteMetricsSink = _state["sink"]
    records = sink.read_all()
    grouped = summarize_by_endpoint(records)
    return {
        endpoint: {
            "total_requests": s.total_requests,
            "total_input_tokens": s.total_input_tokens,
            "total_output_tokens": s.total_output_tokens,
            "total_cost_usd": s.total_cost_usd,
            "total_savings_usd": s.total_savings_usd,
            "cache_hit_rate": s.cache_hit_rate,
        }
        for endpoint, s in grouped.items()
    }


# --- Compression fidelity (semantic similarity of original vs compressed) ----

class FidelityRequest(BaseModel):
    original_text: str
    compressed_text: str
    fidelity_threshold: float = 0.7


class FidelityResponse(BaseModel):
    similarity_score: float
    is_high_fidelity: bool
    reason: str


@app.post("/v1/compress/fidelity", response_model=FidelityResponse)
def compress_fidelity(req: FidelityRequest) -> FidelityResponse:
    result = score_compression_fidelity(
        req.original_text,
        req.compressed_text,
        embed_fn=_state["embedder"],
        fidelity_threshold=req.fidelity_threshold,
    )
    return FidelityResponse(
        similarity_score=result.similarity_score,
        is_high_fidelity=result.is_high_fidelity,
        reason=result.reason,
    )


# --- Reversible compression (compress now, retrieve original later) ----------

class ReversibleCompressRequest(BaseModel):
    text: str
    token_budget: int


class ReversibleCompressResponse(BaseModel):
    retrieval_id: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio_pct: float


@app.post("/v1/compress/reversible", response_model=ReversibleCompressResponse)
def compress_reversible(req: ReversibleCompressRequest) -> ReversibleCompressResponse:
    rc: ReversibleCompressor = _state["reversible_compressor"]
    result = rc.compress(req.text, token_budget=req.token_budget)
    return ReversibleCompressResponse(
        retrieval_id=result.retrieval_id,
        compressed_text=result.compressed_text,
        original_tokens=result.original_tokens,
        compressed_tokens=result.compressed_tokens,
        tokens_saved=result.tokens_saved,
        compression_ratio_pct=result.compression_ratio_pct,
    )


class RetrieveOriginalResponse(BaseModel):
    found: bool
    original_text: str | None = None


@app.get("/v1/compress/reversible/{retrieval_id}", response_model=RetrieveOriginalResponse)
def retrieve_original(retrieval_id: str) -> RetrieveOriginalResponse:
    rc: ReversibleCompressor = _state["reversible_compressor"]
    original = rc.retrieve_original(retrieval_id)
    return RetrieveOriginalResponse(found=original is not None, original_text=original)


# --- Content-aware compression (JSON / code / prose auto-routing) -------------

class ContentAwareCompressRequest(BaseModel):
    text: str
    token_budget: int


class ContentAwareCompressResponse(BaseModel):
    detected_content_type: str
    compressed_text: str
    original_tokens: int
    compressed_tokens: int
    tokens_saved: int
    compression_ratio_pct: float


@app.post("/v1/compress/content-aware", response_model=ContentAwareCompressResponse)
def compress_content_aware(req: ContentAwareCompressRequest) -> ContentAwareCompressResponse:
    cac: ContentAwareCompressor = _state["content_aware_compressor"]
    content_type, result = cac.compress(req.text, token_budget=req.token_budget)
    return ContentAwareCompressResponse(
        detected_content_type=content_type.value,
        compressed_text=result.compressed_text,
        original_tokens=result.original_tokens,
        compressed_tokens=result.compressed_tokens,
        tokens_saved=result.tokens_saved,
        compression_ratio_pct=result.compression_ratio_pct,
    )


# --- Combined pipeline -------------------------------------------------------

class OptimizeRequest(BaseModel):
    query: str
    chunks: list[ChunkIn]
    token_budget: int = 2000
    near_dup_threshold_bits: int = 8
    min_relevance_percentile: float = 0.5
    compress_further: bool = True


class StageBreakdown(BaseModel):
    dedup_kept: int
    dedup_dropped: int
    dedup_exact_duplicates: int
    dedup_near_duplicates: int
    dedup_ms: float

    context_prune_applied: bool
    context_prune_dropped: int
    context_prune_ms: float

    rerank_candidate_count: int
    rerank_top_score: float
    rerank_ms: float

    pack_packed_count: int
    pack_excluded_count: int
    pack_tokens_used: int
    pack_budget_utilization_pct: float
    pack_ms: float

    compress_applied: bool
    compress_pre_tokens: int
    compress_post_tokens: int
    compress_ms: float


class OptimizeResponse(BaseModel):
    packed_chunk_ids: list[str]
    final_text: str
    original_tokens: int
    final_tokens: int
    reduction_pct: float
    recommended_model: str
    complexity_tier: str
    stage_breakdown: StageBreakdown


@app.post("/v1/optimize", response_model=OptimizeResponse)
def optimize(req: OptimizeRequest) -> OptimizeResponse:
    if not req.chunks:  raise HTTPException(status_code=400, detail="chunks must not be empty")

    original_tokens = sum(max(len(c.text) // 4, 1) for c in req.chunks)

    # Stage 1: dedup
    t0 = time.perf_counter()
    dedup_input = [Chunk(chunk_id=c.chunk_id, text=c.text) for c in req.chunks]
    dedup_result = deduplicate_chunks(dedup_input, near_dup_threshold_bits=req.near_dup_threshold_bits)
    dedup_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    pruning_result = prune_low_density_chunks(
        req.query,
        [(c.chunk_id, c.text) for c in dedup_result.kept],
        embed_fn = _state["embedder"],
    )
    context_prune_ms = (time.perf_counter() - t0) * 1000

    # Stage 2: rerank
    t0 = time.perf_counter()
    reranker: CrossEncoderReranker = _state["reranker"]
    candidates = [(cid, text, 0.5) for cid, text in pruning_result.kept_chunks]
    reranked = reranker.rerank(req.query, candidates)
    rerank_ms = (time.perf_counter() - t0) * 1000
    rerank_top_score = reranked[0].rerank_score if reranked else 0.0

    # Stage 3: importance weighting + budget packing
    t0 = time.perf_counter()
    budgeted = estimate_tokens([(r.chunk_id, r.text, r.rerank_score) for r in reranked])
    weighted = apply_importance_weighting(budgeted)
    pack_result = pack_by_budget(
        weighted,
        token_budget=req.token_budget,
        min_relevance_percentile=req.min_relevance_percentile,
    )
    pack_ms = (time.perf_counter() - t0) * 1000

    # Stage 4: compression
    combined_text = " ".join(c.text for c in pack_result.packed)
    compress_pre_tokens = pack_result.total_tokens_used
    t0 = time.perf_counter()
    if req.compress_further:
        compressor: SemanticCompressor = _state["compressor"]
        compression_result = compressor.compress(combined_text, token_budget=int(req.token_budget * 0.7))
        final_text = compression_result.compressed_text
        final_tokens = compression_result.compressed_tokens
    else:
        final_text = combined_text
        final_tokens = pack_result.total_tokens_used
    compress_ms = (time.perf_counter() - t0) * 1000

    routing = classify_complexity(req.query, context_token_count=original_tokens)
    reduction_pct = round((1 - final_tokens / original_tokens) * 100, 1) if original_tokens else 0.0

    breakdown = StageBreakdown(
        dedup_kept=len(dedup_result.kept),
        dedup_dropped=len(dedup_result.dropped),
        dedup_exact_duplicates=dedup_result.exact_duplicates_removed,
        dedup_near_duplicates=dedup_result.near_duplicates_removed,
        dedup_ms=round(dedup_ms, 2),
        context_prune_applied=pruning_result.pruning_applied,
        context_prune_dropped=len(pruning_result.dropped_chunk_ids),
        context_prune_ms=round(context_prune_ms, 2),
        rerank_candidate_count=len(candidates),
        rerank_top_score=rerank_top_score,
        rerank_ms=round(rerank_ms, 2),
        pack_packed_count=len(pack_result.packed),
        pack_excluded_count=len(pack_result.excluded),
        pack_tokens_used=pack_result.total_tokens_used,
        pack_budget_utilization_pct=pack_result.budget_utilization_pct,
        pack_ms=round(pack_ms, 2),
        compress_applied=req.compress_further,
        compress_pre_tokens=compress_pre_tokens,
        compress_post_tokens=final_tokens,
        compress_ms=round(compress_ms, 2),
    )

    return OptimizeResponse(
        packed_chunk_ids=[c.chunk_id for c in pack_result.packed],
        final_text=final_text,
        original_tokens=original_tokens,
        final_tokens=final_tokens,
        reduction_pct=reduction_pct,
        recommended_model=routing.recommended_model,
        complexity_tier=routing.tier.value,
        stage_breakdown=breakdown,
    )


# --- Live cost estimation (pre-flight, before you actually call the LLM) -----

class CostEstimateRequest(BaseModel):
    model_name: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    long_context: bool = False


class CostEstimateResponse(BaseModel):
    estimated_cost_usd: float
    billable_input_tokens: int
    rate_card_used: str


@app.post("/v1/cost/estimate", response_model=CostEstimateResponse)
def cost_estimate(req: CostEstimateRequest) -> CostEstimateResponse:
    tier = PricingTier.LONG_CONTEXT if req.long_context else PricingTier.STANDARD
    try:
        rate = get_rate_card(req.model_name, tier)
    except PricingNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    billable_input = max(req.input_tokens - req.cached_tokens, 0)
    cost = (
        (billable_input / 1_000_000) * rate.input_per_million
        + (req.output_tokens / 1_000_000) * rate.output_per_million
        + (req.cached_tokens / 1_000_000) * rate.cached_per_million
    )
    return CostEstimateResponse(
        estimated_cost_usd=round(cost, 8),
        billable_input_tokens=billable_input,
        rate_card_used=f"{req.model_name} ({tier.value})",
    )


# --- Telemetry / usage dashboard --------------------------------------------

@app.get("/v1/usage")
def usage() -> dict:
    sink: SQLiteMetricsSink = _state["sink"]
    records = sink.read_all()
    s = summarize(records)
    return {
        "total_requests": s.total_requests,
        "total_input_tokens": s.total_input_tokens,
        "total_output_tokens": s.total_output_tokens,
        "total_cost_usd": s.total_cost_usd,
        "total_savings_usd": s.total_savings_usd,
        "cache_hit_rate": s.cache_hit_rate,
    }