"""
context_optimizer/bge_reranker.py

Adapter that wraps BAAI's BGE-reranker (via FlagEmbedding's FlagReranker)
to satisfy the CrossEncoderModel Protocol already defined in reranker.py.

This is deliberately a thin adapter, not a new reranking implementation:
reranker.py's CrossEncoderReranker, rerank(), and inject_reranker() are
all unchanged and fully reused. This module's only job is translating
FlagReranker's actual method signature (.compute_score()) into the
shape reranker.py already expects (.predict()) — so swapping between
the original sentence-transformers CrossEncoder and BGE-reranker is a
one-line change at the call site (which model/adapter you construct),
not a rewrite of any reranking logic.

Usage:
    from token_optimizer.context_optimizer.bge_reranker import BGEReranker
    from token_optimizer.context_optimizer.reranker import inject_reranker

    bge_model = BGEReranker()  # lazy-loads on first .predict() call
    reranker = inject_reranker(bge_model, model_name="BAAI/bge-reranker-base")
    results = reranker.rerank(query, candidates, top_k=5)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from FlagEmbedding import FlagReranker as _FlagRerankerType

DEFAULT_BGE_MODEL_NAME = "BAAI/bge-reranker-base"


class BGEReranker:
    """
    Satisfies the CrossEncoderModel Protocol (a .predict(pairs) ->
    list[float] method) by wrapping FlagEmbedding's FlagReranker, whose
    native method is .compute_score(pairs) instead.

    Lazy-loads the underlying FlagReranker on first .predict() call,
    matching the same lazy-load philosophy as CrossEncoderReranker
    itself — constructing a BGEReranker instance must not force a model
    download or GPU/CPU allocation before it's actually used.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_BGE_MODEL_NAME,
        *,
        use_fp16: bool = False,
    ) -> None:
        # use_fp16 defaults to False here (unlike many BGE examples that
        # default to True) because fp16 requires a CUDA GPU to actually
        # speed things up — on CPU-only torch (this project's current
        # setup, per the hardware roadmap), fp16 either does nothing or
        # can be slower/unsupported. Flip to True once real GPU hardware
        # is available.
        self._model_name = model_name
        self._use_fp16 = use_fp16
        self._model: "_FlagRerankerType | None" = None

    def _load_model(self) -> "_FlagRerankerType":
        if self._model is None:
            try:
                from FlagEmbedding import FlagReranker
            except ImportError as exc:
                raise ImportError(
                    "FlagEmbedding not installed. Run: "
                    "pip install FlagEmbedding "
                    "(and pip install torch --index-url "
                    "https://download.pytorch.org/whl/cpu for CPU-only torch)"
                ) from exc
            self._model = FlagReranker(self._model_name, use_fp16=self._use_fp16)
        return self._model

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        """
        Matches CrossEncoderModel.predict()'s expected signature exactly,
        so this object can be passed directly into
        reranker.inject_reranker() or assigned to
        CrossEncoderReranker._model with no other code changes needed.
        """
        if not pairs:
            return []
        model = self._load_model()
        # FlagReranker.compute_score accepts a list of [query, text]
        # pairs (as lists, not tuples) and a single pair as a flat list
        # rather than a list-of-one — normalize_pairs handles both shapes
        # so callers never need to know this quirk.
        pair_lists = [[query, text] for query, text in pairs]
        scores = model.compute_score(pair_lists)
        # compute_score returns a single float (not a list) when given
        # exactly one pair — normalize to always return a list, matching
        # the CrossEncoderModel.predict() contract.
        if isinstance(scores, float):
            return [scores]
        return list(scores)