# Dockerfile for token_optimizer
#
# Real resource requirement, confirmed via actual testing this session
# (not a guess): BGE-reranker + MiniLM embedder + two separate spaCy
# models (en_core_web_sm for importance scoring, en_core_web_lg for
# Presidio/PII) + optionally LLMLingua (~2.24GB) already caused one real
# OOM crash when stacked together during testing. Deploy this with AT
# LEAST 4GB RAM available to the container -- 2GB or less WILL likely
# crash under real use, not just under stress testing.

FROM python:3.12-slim

WORKDIR /app

# System dependencies needed by some ML libraries (torch, spacy) to
# build/run correctly on a slim base image.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Heavy model downloads happen at BUILD time here, not at container
# startup -- avoids a slow/flaky first request in production, and means
# the container image itself is self-contained (no internet access
# needed at runtime just to load models, only for real LLM API calls
# if/when those get added).
RUN python -m spacy download en_core_web_sm
RUN python -m spacy download en_core_web_lg

COPY . .

# Persistent SQLite files (semantic_cache.db, gemini_cache_manager.db,
# token_optimizer_service.db) live here -- this directory MUST be
# mounted as a persistent volume in production (see docker-compose.yml),
# or every container restart/redeploy silently wipes the persistence
# work this project already proved out via real restart tests.
RUN mkdir -p /app/data
VOLUME /app/data

EXPOSE 8000

# --workers 1 is deliberate, not an oversight: the reranker/embedder
# are loaded ONCE per process into _state and shared across requests
# (see api/main.py's lifespan()) -- multiple uvicorn workers would each
# load a FULL separate copy of every model, multiplying the already-
# significant memory footprint per worker. Scale by giving this one
# process more CPU/RAM first; only move to multiple workers (with the
# memory cost that implies) if you specifically need more throughput
# than the semaphore-guarded single process provides.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]