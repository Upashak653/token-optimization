"""
test_llmlingua_live.py

One-off manual test script: runs a REAL LLMLingua-2 compression (not
mocked) against the same payment/quote sample text used earlier for
SemanticCompressor, so the two can be compared side by side.

Run from the project root:
    python test_llmlingua_live.py

First run downloads the LLMLingua-2 model (~500MB-1GB) via Hugging Face.
"""

from token_optimizer.context_optimizer.llmlingua_compressor import LLMLinguaCompressor

text = (
    "Hello, thank you for contacting support today. "
    "The customer contacted us because they are experiencing an issue with their payment transaction. "
    "Payment amount was $52,000 on 18 Aug 2026. "
    'The customer says: "I did not authorize this transaction." '
    "We appreciate your patience while we look into this."
)

compressor = LLMLinguaCompressor()
result = compressor.compress(text, token_budget=30)

print("=" * 60)
print("Original tokens:  ", result.original_tokens)
print("Compressed tokens:", result.compressed_tokens)
print("Tokens saved:     ", result.tokens_saved)
print("Compression ratio:", f"{result.compression_ratio_pct}%")
print("=" * 60)
print("Compressed text:")
print(result.compressed_text)
print("=" * 60)