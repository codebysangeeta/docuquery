"""Pure metric functions."""

import numpy as np

from docuquery.retriever import RetrievedChunk
from eval.dataset import Item


def first_hit(item: Item, retrieved: list[RetrievedChunk]) -> int | None:
    """Rank (from 1) of the first passage from a correct page, or None if there is none."""
    for rank, result in enumerate(retrieved, start=1):
        if result.chunk.source == item.source and result.chunk.page in item.pages:
            return rank
    return None


def hit_rate(ranks: list[int | None], k: int) -> float:
    """Share of questions with a correct page among the first ``k`` passages."""
    return mean([rank is not None and rank <= k for rank in ranks])


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of ``1 / rank``, counting misses as 0."""
    return mean([1 / rank if rank else 0.0 for rank in ranks])


def mean(values: list[float]) -> float:
    """Average, or NaN for an empty list."""
    return float(np.mean(values)) if values else float("nan")


def percentile(values: list[float], q: float) -> float:
    """Percentile with linear interpolation."""
    return float(np.percentile(values, q))
