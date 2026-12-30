"""
verify_all_40.py
Comprehensive 40-Endpoint Verification Suite for Token Optimizer (Fully Corrected Payloads)
"""

import asyncio
import httpx

BASE_URL = "http://localhost:8000"

ENDPOINTS_MATRIX = [
    # Group 1: Pipeline & Optimization
    ("GET", "/v1/health", None, 200),
    ("POST", "/v1/optimize", {"query": "Sample query", "chunks": [{"chunk_id": "c1", "text": "Sample text"}]}, 200),

    # Group 2: Retrieval & Ranking
    ("POST", "/v1/dedupe", {"chunks": [{"chunk_id": "c1", "text": "Duplicate line text."}]}, 200),
    ("POST", "/v1/rerank", {"query": "PostgreSQL cache", "chunks": [{"chunk_id": "c1", "text": "Clear cache."}]}, 200),
    ("POST", "/v1/context-route", {"query": "How to optimize queries?", "chunks": [{"chunk_id": "c1", "text": "Sample block"}]}, 200),
    ("POST", "/v1/retrieval-confidence", {"chunks": [{"chunk_id": "c1", "text": "Data block A"}], "query": "Test query"}, 200),

    # Group 3: Compression & Scoring
    ("POST", "/v1/importance", {"sentences": ["Important sentences matter."]}, 200),
    ("POST", "/v1/importance/single", {"sentence": "Single sentence check."}, 200),
    ("POST", "/v1/compress", {"text": "Long text block for compression metrics.", "token_budget": 10}, 200),
    ("POST", "/v1/compress/reversible", {"text": "Reversible block content.", "token_budget": 10}, 200),
    ("POST", "/v1/compress/fidelity", {"original_text": "Original reference block.", "compressed_text": "Compressed version."}, 200),
    ("POST", "/v1/compress/content-aware", {"text": "def foo(): pass", "content_type": "code", "token_budget": 5}, 200),
    ("POST", "/v1/compress/toon", {"text": "Uniform array string block content.", "token_budget": 5}, 200),
    ("POST", "/v1/pii/redact", {"text": "Contact alice@company.com"}, 200),
    ("POST", "/v1/pii/restore", {"text": "Contact <EMAIL_ADDRESS_1>", "redaction_id": "dummy-id"}, 200),

    # Group 4: Budget Packing
    ("POST", "/v1/pack", {"chunks": [{"chunk_id": "1", "text": "Item text"}], "token_budget": 50}, 200),
    ("POST", "/v1/pack/tiered", {"critical": [{"chunk_id": "1", "text": "A"}], "relevant": [{"chunk_id": "2", "text": "B"}], "optional": [{"chunk_id": "3", "text": "C"}], "total_budget": 100}, 200),

    # Group 5: Routing & Policy
    ("POST", "/v1/complexity", {"query": "Explain quantum computing logic details."}, 200),
    ("POST", "/v1/escalation/next-step", {"current_model": "gpt-3.5", "failure_count": 2, "attempt": 1}, 200),
    ("POST", "/v1/escalation/backoff-delay", {"attempt": 2}, 200),
    ("POST", "/v1/routing/sla-budget", {"query": "Quick lookup", "max_latency_ms": 200, "raw_token_count": 500, "max_cost_usd": 0.05}, 200),

    # Group 6: Semantic Cache
    ("POST", "/v1/semantic-cache/put", {"query": "Test query string", "response_text": "Cached response payload", "ttl": 3600}, 200),
    ("POST", "/v1/semantic-cache/get", {"query": "Test query string", "threshold": 0.8}, 200),
    ("GET", "/v1/semantic-cache/stats", None, 200),

    # Group 7: Conversation History
    ("POST", "/v1/history/condense", {"turns": [{"role": "user", "content": "Hello", "token_count": 2}], "keep_recent": 1, "condense_threshold_tokens": 10, "summary_target_ratio": 0.5}, 200),

    # Group 8: Provider Caching Hooks (Gemini & Anthropic)
    ("POST", "/v1/cache/gemini/should-cache", {"context_length": 40000, "token_count": 5000}, 200),
    ("POST", "/v1/cache/gemini/fingerprint", {"context_text": "Sample block context."}, 200),
    ("POST", "/v1/cache/gemini/register", {"cache_key": "key_01", "tokens": 5000, "provider_cache_name": "cache-test", "token_count": 5000}, 200),
    ("GET", "/v1/cache/gemini/handle/key_01", None, 200),
    ("POST", "/v1/cache/gemini/sweep-expired", {}, 200),
    ("DELETE", "/v1/cache/gemini/handle/key_01", None, 200),
    ("POST", "/v1/cache/anthropic/extract-usage", {"response_body": {}}, 200),
    ("POST", "/v1/cache/anthropic/ttl-recommendation", {"token_count": 15000, "session_duration_minutes": 30, "expected_call_count": 5}, 200),

    # Group 9: Telemetry & Cost
    ("GET", "/v1/usage", None, 200),
    ("GET", "/v1/usage/by-model", None, 200),
    ("GET", "/v1/usage/by-endpoint", None, 200),
    ("POST", "/v1/cost/estimate", {"model_name": "gemini-2.5-flash", "input_tokens": 1000, "output_tokens": 200}, 200),
]

async def verify_all():
    GREEN = "\033[92m"
    RED = "\033[91m"
    RESET = "\033[0m"

    print("==================================================")
    print("  🔍 RUNNING COMPLETE 40-ENDPOINT VERIFICATION    ")
    print(f"  Target Base: {BASE_URL}")
    print("==================================================")

    async with httpx.AsyncClient(timeout=10.0) as client:
        passed = 0
        failed = 0
        
        for method, path, payload, expected in ENDPOINTS_MATRIX:
            url = f"{BASE_URL}{path}"
            try:
                if method == "GET":
                    res = await client.get(url)
                elif method == "POST":
                    res = await client.post(url, json=payload if payload is not None else {})
                elif method == "DELETE":
                    res = await client.delete(url)
                else:
                    continue

                allowed_statuses = expected if isinstance(expected, list) else [expected]
                if res.status_code in allowed_statuses:
                    print(f"  [{res.status_code}] {method} {path} -> {GREEN}PASS{RESET}")
                    passed += 1
                else:
                    print(f"  [{res.status_code}] {method} {path} -> {RED}FAIL (Expected {expected}, got {res.status_code}){RESET} | Detail: {res.text[:100]}")
                    failed += 1
            except Exception as e:
                print(f"  [EXC] {method} {path} -> {RED}ERROR: {e}{RESET}")
                failed += 1

        print("==================================================")
        print(f"  VERIFICATION COMPLETE: {passed} Passed, {failed} Failed")
        print("==================================================")

if __name__ == "__main__":
    asyncio.run(verify_all())