# token_optimizer

A production-grade token optimization middleware for LLM and RAG pipelines. Sits between retrieval and generation, deciding **what** content reaches an LLM, **how much** it costs, and **how safely** it gets there.

Built and validated against real, production-shaped enterprise documents — not just synthetic test cases. 630+ tests, real bugs found and fixed through actual production data, and a working REST API with a categorized testing frontend.

## Why this exists

Sending raw retrieved context to an LLM is expensive, slow, and risky:
- **Expensive** — you pay for every token, including duplicates and irrelevant filler
- **Slow** — larger contexts mean slower responses and lower throughput under load
- **Risky** — personal data, credentials, or hidden instructions in retrieved documents shouldn't reach an external API unfiltered

`token_optimizer` addresses all three, as a composable pipeline you can call end-to-end or endpoint-by-endpoint.

## What it does

| Category | Capabilities |
|---|---|
| **Retrieval quality** | Exact + near-duplicate detection, real cross-encoder reranking (BGE), pre-flight density/coherence gating, retrieval self-consistency checking |
| **Compression** | Three backends (rule-based extractive, LLMLingua-2 token-level, TOON for structured JSON), automatic content-type routing (JSON/code/prose), reversible compression (nothing is ever permanently lost), embedding-based fidelity scoring, deterministic fact-preservation checking (catches numeric/date drift that embedding similarity can't) |
| **Budget management** | Knapsack-style token budget packing with relevance floors, tiered priority packing (critical/relevant/optional), SLA-based cost-ceiling routing (guarantees a dollar budget by choosing model + compression level) |
| **Model routing** | Complexity-based cheap/expensive model routing, escalation policy for failures (backoff → slice → compress → fallback model) |
| **Caching** | Persistent (SQLite-backed, survives restarts) semantic response caching, Gemini/Anthropic provider-cache lifecycle bookkeeping, TTL cost-optimization recommendations |
| **Security** | PII detection and reversible redaction (10+ entity types via Presidio), extensible custom entity patterns |
| **Observability** | Per-request cost/token telemetry, usage breakdowns by model/endpoint, pre-flight cost estimation, live dashboard |

## Architecture

```
Retrieved chunks
      │
      ▼
┌─────────────────────────────────────────────┐
│  1. Dedup           (exact + near-duplicate) │
│  2. Context pruning (density-based filter)   │
│  3. Rerank          (BGE cross-encoder)      │
│  4. Budget packing  (relevance-weighted)     │
│  5. Compression     (rule-based/LLMLingua)   │
│  6. Model routing   (complexity-based)       │
└─────────────────────────────────────────────┘
      │
      ▼
Optimized context ──► LLM call (your own integration)
```

Every stage is independently callable via its own REST endpoint, or run together through `/v1/optimize` with a full per-stage breakdown in the response.

## Quick start

### Local

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg   # needed for PII detection
uvicorn api.main:app --reload
```

Open `index.html` in a browser for the full interactive testing frontend (categorized tabs, one per endpoint).

### Docker

```bash
docker build -f deploy/Dockerfile -t token-optimizer .
docker run -p 8000:8000 --env-file .env -v token_optimizer_data:/app/data token-optimizer
```

> **Resource note**: this stack loads several real ML models (BGE reranker, sentence-transformer embedder, optionally LLMLingua-2 and two spaCy models). Budget at least **4GB RAM**.

## Example: optimize a real request

```bash
curl -X POST http://localhost:8000/v1/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the refund policy?",
    "chunks": [
      {"chunk_id": "c1", "text": "Refunds are processed within 30 days of purchase."},
      {"chunk_id": "c2", "text": "The weather today is sunny."},
      {"chunk_id": "c3", "text": "Refunds are processed within 30 days."}
    ],
    "token_budget": 100
  }'
```

Response includes the optimized text, token counts before/after, and a full stage breakdown showing exactly what was deduplicated, pruned, reranked, and compressed.

## Testing

```bash
python -m pytest tests/ -v
```

630+ tests, including:
- Unit tests for every module
- Regression tests, based on bugs found by running enterprise-style documents through the pipeline
- Concurrency/stress testing (`tests/load/`) — escalating load tests that found and validated a fix for a real timeout issue under concurrent access
- Cross-domain generalization tests (structural detectors validated against multiple, unrelated document styles)

## What's been genuinely validated

- **Real bugs found and fixed via actual production-shaped data**, not assumptions — including a case where document titles scored higher than real content, and a case where domain-specific technical identifiers were invisible to entity detection
- **Real concurrency limits measured and addressed** — found request timeouts under load, fixed with a semaphore, verified with before/after data
- **Real persistence proven** — caches confirmed to survive actual process kills and restarts, not just assumed to work
- **Two self-inflicted regressions caught before shipping** — a percentile-based pruning fix and a structural metadata detector each had a first version that introduced a new bug, caught by the same testing discipline applied throughout

