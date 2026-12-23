import numpy as np
import pytest

from docuquery.index import HybridIndex
from docuquery.ingest import Chunk
from docuquery.retriever import (
    CrossEncoderReranker,
    Retriever,
    SearchMode,
    reciprocal_rank_fusion,
)
from tests.conftest import FakeEmbedder


class ElephantReranker:
    """Prefers any passage about elephants, whatever the question."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [1.0 if "Elephants" in passage else 0.0 for passage in passages]


class MisledEmbedder(FakeEmbedder):
    """Mistakes the unfamiliar code XK42 for a question about penguins."""

    def embed(self, texts: list[str]) -> np.ndarray:
        return super().embed(["penguins" if text == "XK42" else text for text in texts])


def build(chunks: list[Chunk], embedder: FakeEmbedder, **kwargs) -> Retriever:
    index = HybridIndex(embedder.name)
    index.add(chunks, embedder.embed([chunk.text for chunk in chunks]))
    return Retriever(index, embedder, **kwargs)


def test_rrf_scores_and_order() -> None:
    fused = reciprocal_rank_fusion([[1, 2], [2, 3]], k=60)

    assert [item for item, _ in fused] == [2, 1, 3]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_of_nothing_is_empty() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


@pytest.mark.parametrize("mode", list(SearchMode))
def test_retrieves_the_relevant_chunk(
    chunks: list[Chunk], embedder: FakeEmbedder, mode: SearchMode
) -> None:
    results = build(chunks, embedder).retrieve("largest planet", 2, mode)

    assert len(results) == 2
    assert results[0].chunk.citation == "[space.pdf, p.1]"
    assert results[0].score >= results[1].score


def test_hybrid_finds_keywords_that_vectors_miss(chunks: list[Chunk]) -> None:
    retriever = build(chunks, MisledEmbedder())

    hybrid = retriever.retrieve("XK42", 1, SearchMode.HYBRID)
    vector = retriever.retrieve("XK42", 1, SearchMode.VECTOR)

    assert "XK42" in hybrid[0].chunk.text
    assert "Penguins" in vector[0].chunk.text


def test_reranker_reorders_the_wider_candidate_pool(
    chunks: list[Chunk], embedder: FakeEmbedder
) -> None:
    retriever = build(chunks, embedder, reranker=ElephantReranker())

    assert "Elephants" not in retriever.retrieve("telescope XK42", 1)[0].chunk.text
    assert "Elephants" in retriever.retrieve("telescope XK42", 1, rerank=True)[0].chunk.text


def test_blank_query_and_empty_index_return_nothing(
    chunks: list[Chunk], embedder: FakeEmbedder
) -> None:
    assert build(chunks, embedder).retrieve("  ", 3) == []
    assert Retriever(HybridIndex(embedder.name), embedder).retrieve("planet", 3) == []


def test_invalid_arguments_are_rejected(chunks: list[Chunk], embedder: FakeEmbedder) -> None:
    retriever = build(chunks, embedder)
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("planet", 0)
    with pytest.raises(ValueError, match="reranker"):
        retriever.retrieve("planet", 1, rerank=True)


def test_cross_encoder_rejects_nan_scores() -> None:
    class BrokenModel:
        def predict(self, pairs: list, show_progress_bar: bool) -> list[float]:
            return [float("nan")] * len(pairs)

    reranker = CrossEncoderReranker("broken")
    reranker.__dict__["_model"] = BrokenModel()  # pre-fills the cached property

    with pytest.raises(RuntimeError, match="invalid scores"):
        reranker.score("question", ["passage"])
