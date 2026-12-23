"""Hybrid retrieval with reciprocal rank fusion and optional re-ranking."""

import math
from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, Protocol

from docuquery.embeddings import Embedder
from docuquery.index import HybridIndex
from docuquery.ingest import Chunk
from docuquery.torch_utils import realign_parameters

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

RRF_K = 60  # standard constant from the original RRF paper; damps the effect of top ranks


class SearchMode(StrEnum):
    """Which first-stage searches to run."""

    VECTOR = "vector"
    HYBRID = "hybrid"


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk with its final score. Scores are only comparable within one result list."""

    chunk: Chunk
    score: float


class Reranker(Protocol):
    """Anything that scores passages against a query (higher is more relevant)."""

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Cross-encoder re-ranker that loads its model on first use."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name

    @cached_property
    def _model(self) -> "CrossEncoder":
        from sentence_transformers import CrossEncoder  # slow import, so deferred

        encoder = CrossEncoder(self._model_name, device="cpu")
        realign_parameters(encoder.model)
        return encoder

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Score each passage by reading it together with the query."""
        pairs = [(query, text) for text in passages]
        scores = [float(score) for score in self._model.predict(pairs, show_progress_bar=False)]
        # Sorting by NaN silently keeps the old order, which would look like a working re-ranker.
        if not all(math.isfinite(score) for score in scores):
            raise RuntimeError(f"Re-ranker '{self._model_name}' returned invalid scores.")
        return scores


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge rankings by summing ``1 / (k + rank)`` per item; return (item, score), best first."""
    scores: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class Retriever:
    """Finds the chunks most relevant to a question."""

    def __init__(
        self,
        index: HybridIndex,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidate_k: int = 20,
    ) -> None:
        self._index = index
        self._embedder = embedder
        self._reranker = reranker
        self._candidate_k = candidate_k

    def retrieve(
        self,
        query: str,
        top_k: int,
        mode: SearchMode = SearchMode.HYBRID,
        rerank: bool = False,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` best chunks, optionally re-ranking a wider candidate pool."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if rerank and self._reranker is None:
            raise ValueError("rerank=True needs a reranker")
        if not query.strip() or not len(self._index):
            return []

        candidates = self._search(query, max(self._candidate_k, top_k), mode)
        if rerank:
            candidates = self._rerank(query, candidates)
        return candidates[:top_k]

    def _search(self, query: str, k: int, mode: SearchMode) -> list[RetrievedChunk]:
        rankings = [self._index.vector_search(self._embedder.embed([query])[0], k)]
        if mode is SearchMode.HYBRID:
            rankings.append(self._index.keyword_search(query, k))
        return [
            RetrievedChunk(self._index.chunks[row], score)
            for row, score in reciprocal_rank_fusion(rankings)
        ]

    def _rerank(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        assert self._reranker is not None  # guaranteed by retrieve()
        scores = self._reranker.score(query, [item.chunk.text for item in candidates])
        rescored = [
            RetrievedChunk(item.chunk, score)
            for item, score in zip(candidates, scores, strict=True)
        ]
        return sorted(rescored, key=lambda item: -item.score)
