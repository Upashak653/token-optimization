"""Quickstart: fit retrieved chunks into a token budget, then verify no hard facts were lost.
Needs no model downloads or API keys:  python examples/quickstart.py
"""
from token_optimizer.context_optimizer.compressor import SemanticCompressor
from token_optimizer.context_optimizer.fact_preservation_checker import check_fact_preservation
from token_optimizer.context_optimizer.rag_budgeter import (
    apply_importance_weighting, estimate_tokens, pack_by_budget,
)

# (chunk_id, text, retrieval_relevance)
chunks = [
    ("c1", "Hello, thank you for contacting support today. We appreciate your patience.", 0.80),
    ("c2", 'Payment of $52,000 on 18 Aug 2026: "I did not authorize this transaction."', 0.75),
    ("c3", "The customer contacted us about an issue with a transaction.", 0.78),
    ("c4", "Account ID: 839291, John Smith, flagged for review on 19 Aug 2026.", 0.60),
    ("c5", "We appreciate your business and look forward to resolving this soon.", 0.55),
]

budgeted = apply_importance_weighting(estimate_tokens(chunks))
result = pack_by_budget(budgeted, token_budget=40)
print("kept   :", [c.chunk_id for c in result.packed])
print("dropped:", [c.chunk_id for c in result.excluded])
print(f"tokens : {result.total_tokens_used}/{result.budget} ({result.budget_utilization_pct}% of budget)")

# Compress one long passage, then check numbers/dates survived.
text = " ".join(c[1] for c in chunks)
comp = SemanticCompressor().compress(text, token_budget=60)
check = check_fact_preservation(text, comp.compressed_text)
print(f"compressed {comp.original_tokens} -> {comp.compressed_tokens} tokens "
      f"({comp.compression_ratio_pct}% removed); facts kept: {check.preservation_rate:.0%}")
