# token-optimizer-sdk

Cut the token cost of RAG / LLM calls **before** they reach the model. A composable toolkit: each piece works on its own.

| Piece | What it does | Extra needed |
|---|---|---|
| `deduplicate_chunks` | exact (SHA-256) + near-duplicate (SimHash) removal | spaCy `en_core_web_lg` |
| `pack_by_budget` + `apply_importance_weighting` | value-per-token knapsack packing; keeps chunks with numbers, dates, quotes | none |
| `SemanticCompressor` | extractive, sentence-level compression to a token budget | none |
| `check_fact_preservation` | deterministic check that amounts/dates/percentages survived compression | none |
| `CrossEncoderReranker`, `LLMLinguaCompressor`, `compress_json_toon` | rerank / token-level / TOON compression | `[rerank]`, `[llmlingua]`, `[toon]` |
| `PIIRedactor`, `PromptGuard`, `OutputGuard` | reversible PII redaction, injection/secret scanning | `[pii]`, `[guard]` |
| `track_tokens`, `calculate_cost_usd` | per-call token/cost telemetry (SQLite sink) | none |

## Install

```bash
pip install token-optimizer-sdk              # core
pip install "token-optimizer-sdk[rerank,pii]"  # add what you need
python -m spacy download en_core_web_lg      # only if you use deduplicate_chunks
```

The import name is `token_optimizer`.

## Example

```python
from token_optimizer.context_optimizer.rag_budgeter import (
    apply_importance_weighting, estimate_tokens, pack_by_budget)

chunks = [("c1", "Thank you for contacting support.", 0.8),
          ("c2", 'Payment of $52,000 on 18 Aug 2026: "I did not authorize this."', 0.75)]
result = pack_by_budget(apply_importance_weighting(estimate_tokens(chunks)), token_budget=20)
print([c.chunk_id for c in result.packed], result.total_tokens_used)
```

Full runnable version: [`examples/quickstart.py`](examples/quickstart.py). Token counts default to a `chars/4` estimate; pass your provider's tokenizer as `token_counter` for exact budgets.

## REST service

The repo also ships a FastAPI service and test UI (`api/`, not part of the pip package): see [docs/api-service.md](docs/api-service.md).

## Development

```bash
pip install -e ".[dev]" && python -m pytest tests/
```
