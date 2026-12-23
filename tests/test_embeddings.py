import numpy as np

from docuquery.embeddings import CachingEmbedder
from tests.conftest import FakeEmbedder


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return super().embed(texts)


def test_repeated_documents_are_embedded_once() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner)

    first, second = embedder.embed(["a", "b"]), embedder.embed(["a", "b"])

    assert inner.calls == 1
    assert np.array_equal(first, second)
    assert embedder.name == inner.name


def test_oldest_document_is_forgotten_first() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner, max_documents=2)
    for texts in (["a", "b"], ["c", "d"], ["a", "b"], ["e", "f"], ["a", "b"]):
        embedder.embed(texts)
    assert inner.calls == 3

    embedder.embed(["c", "d"])
    assert inner.calls == 4


def test_questions_are_not_cached() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner)
    embedder.embed(["question"])
    embedder.embed(["question"])
    assert inner.calls == 2
