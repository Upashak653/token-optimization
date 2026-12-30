"""
tests/load/concurrency_test.py

Concurrency/load test for the token_optimizer FastAPI service. Fires
many requests at once against a MIX of endpoints -- some cheap/pure-
logic (dedupe, complexity), some backed by shared heavy models
(rerank, context-route, semantic-cache) -- to check whether the
service handles simultaneous requests correctly, not just quickly.

WHY THIS MATTERS SPECIFICALLY FOR THIS SERVICE: reranker, embedder, and
(if used) llmlingua_compressor are loaded ONCE at startup and stored in
_state, shared across every request (see api/main.py's lifespan()).
That's the right design for avoiding repeated model-load cost -- but it
also means every concurrent request is calling .encode()/.predict() on
the SAME model object at the same time. sentence-transformers models
are not universally guaranteed thread-safe for concurrent forward
passes on every backend/configuration -- this script exists to find
out empirically whether that's a real problem for THIS deployment,
rather than assuming either way.

This is a plain script, not a pytest suite -- it must be run against a
REAL, already-running instance of the service (uvicorn api.main:app),
since there is nothing meaningful to unit-test about live concurrent
HTTP behavior in isolation. Run it locally first (see USAGE below)
before ever pointing it at a shared/production deployment, since a
large enough load can meaningfully stress a machine that's also running
other things.

USAGE:
    # 1. In one terminal, start the real service:
    uvicorn api.main:app

    # 2. In a second terminal, run this script:
    python tests/load/concurrency_test.py

    # Optional flags:
    python tests/load/concurrency_test.py --concurrency 20 --requests-per-endpoint 30 --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from dataclasses import dataclass, field

import httpx


@dataclass
class EndpointResult:
    endpoint: str
    latencies_ms: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    success_count: int = 0
    failure_count: int = 0


# A deliberate MIX: cheap pure-logic endpoints (no shared model) plus
# heavy model-backed endpoints (reranker, embedder) -- concurrency
# problems specific to shared model state will only show up in the
# second group, so both need real coverage, not just the fast ones.
ENDPOINTS_TO_TEST = [
    {
        "name": "dedupe (cheap, no shared model)",
        "path": "/v1/dedupe",
        "method": "POST",
        "body": {
            "chunks": [
                {"chunk_id": "c1", "text": "Payment was $52,000."},
                {"chunk_id": "c2", "text": "The weather is sunny."},
            ],
            "near_dup_threshold_bits": 8,
        },
    },
    {
        "name": "complexity (cheap, no shared model)",
        "path": "/v1/complexity",
        "method": "POST",
        "body": {"query": "Please analyze this in detail.", "context_token_count": 0},
    },
    {
        "name": "rerank (HEAVY, shared BGE reranker model)",
        "path": "/v1/rerank",
        "method": "POST",
        "body": {
            "query": "refund policy",
            "chunks": [
                {"chunk_id": "c1", "text": "Refunds are processed within 30 days."},
                {"chunk_id": "c2", "text": "The weather is sunny."},
            ],
        },
    },
    {
        "name": "context-route (HEAVY, shared embedder model)",
        "path": "/v1/context-route",
        "method": "POST",
        "body": {
            "query": "refund policy",
            "chunks": [
                {"chunk_id": "c1", "text": "Refunds are processed within 30 days."},
                {"chunk_id": "c2", "text": "The weather is sunny."},
            ],
        },
    },
    {
        "name": "semantic-cache get (HEAVY, shared embedder + shared SQLite file)",
        "path": "/v1/semantic-cache/get",
        "method": "POST",
        "body": {"query": "what is the refund policy"},
    },
]


async def _single_request(client: httpx.AsyncClient, endpoint: dict, base_url: str) -> tuple[float, str | None]:
    """Returns (latency_ms, error_message_or_None)."""
    start = time.perf_counter()
    try:
        response = await client.post(
            base_url + endpoint["path"], json=endpoint["body"], timeout=60.0
        ) if endpoint["method"] == "POST" else await client.get(
            base_url + endpoint["path"], timeout=60.0
        )
        latency_ms = (time.perf_counter() - start) * 1000
        if response.status_code >= 400:
            return latency_ms, f"HTTP {response.status_code}: {response.text[:200]}"
        return latency_ms, None
    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        return latency_ms, f"{type(exc).__name__}: {exc}"


async def run_load_test(base_url: str, concurrency: int, requests_per_endpoint: int) -> dict[str, EndpointResult]:
    results: dict[str, EndpointResult] = {
        ep["name"]: EndpointResult(endpoint=ep["name"]) for ep in ENDPOINTS_TO_TEST
    }

    semaphore = asyncio.Semaphore(concurrency)

    async def bounded_request(client: httpx.AsyncClient, endpoint: dict):
        async with semaphore:
            latency_ms, error = await _single_request(client, endpoint, base_url)
            result = results[endpoint["name"]]
            result.latencies_ms.append(latency_ms)
            if error:
                result.failure_count += 1
                result.errors.append(error)
            else:
                result.success_count += 1

    async with httpx.AsyncClient() as client:
        tasks = []
        for endpoint in ENDPOINTS_TO_TEST:
            for _ in range(requests_per_endpoint):
                tasks.append(bounded_request(client, endpoint))
        # Fire everything concurrently (bounded by the semaphore) --
        # this is the actual "many requests at once" load, not a
        # sequential loop with async syntax.
        await asyncio.gather(*tasks)

    return results


def print_report(results: dict[str, EndpointResult], concurrency: int, total_wall_time_s: float) -> None:
    print("\n" + "=" * 78)
    print(f"CONCURRENCY TEST REPORT  (concurrency={concurrency}, wall time={total_wall_time_s:.1f}s)")
    print("=" * 78)

    total_requests = 0
    total_failures = 0

    for name, result in results.items():
        n = len(result.latencies_ms)
        total_requests += n
        total_failures += result.failure_count
        if n == 0:
            continue

        sorted_latencies = sorted(result.latencies_ms)
        p50 = sorted_latencies[int(n * 0.50)]
        p95 = sorted_latencies[min(int(n * 0.95), n - 1)]
        p99 = sorted_latencies[min(int(n * 0.99), n - 1)]
        mean = statistics.mean(result.latencies_ms)

        print(f"\n{name}")
        print(f"  requests: {n}   success: {result.success_count}   failures: {result.failure_count}")
        print(f"  latency ms  -  mean: {mean:.0f}  p50: {p50:.0f}  p95: {p95:.0f}  p99: {p99:.0f}  max: {max(result.latencies_ms):.0f}")
        if result.errors:
            unique_errors = set(result.errors)
            print(f"  sample errors ({len(unique_errors)} unique):")
            for err in list(unique_errors)[:3]:
                print(f"    - {err}")

    print("\n" + "-" * 78)
    print(f"TOTAL: {total_requests} requests, {total_failures} failures ({total_failures/total_requests*100 if total_requests else 0:.1f}%)")
    print("-" * 78)

    if total_failures == 0:
        print("\nNo request failures at this concurrency level.")
    else:
        print(
            "\nSome requests failed. Check the sample errors above -- "
            "repeated timeouts or 500s specifically on the HEAVY "
            "(model-backed) endpoints under concurrent load would "
            "suggest a real thread-safety or resource-contention issue "
            "worth investigating, not just normal variance."
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Concurrency/load test for token_optimizer service")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Base URL of the running service")
    parser.add_argument("--concurrency", type=int, default=10, help="Max simultaneous in-flight requests")
    parser.add_argument(
        "--requests-per-endpoint", type=int, default=20, help="Total requests to send to each endpoint"
    )
    args = parser.parse_args()

    print(f"Starting load test against {args.base_url}")
    print(f"Concurrency: {args.concurrency}, requests per endpoint: {args.requests_per_endpoint}")
    print(f"Total requests: {args.concurrency and len(ENDPOINTS_TO_TEST) * args.requests_per_endpoint}")
    print("Make sure `uvicorn api.main:app` is already running in another terminal.\n")

    start = time.perf_counter()
    results = asyncio.run(run_load_test(args.base_url, args.concurrency, args.requests_per_endpoint))
    wall_time = time.perf_counter() - start

    print_report(results, args.concurrency, wall_time)


if __name__ == "__main__":
    main()