import json
from pathlib import Path

import numpy as np
import pytest

from docuquery.index import CHUNKS_FILE, HybridIndex, IndexLoadError, tokenize
from docuquery.ingest import Chunk
from tests.conftest import FakeEmbedder


@pytest.fixture
def index(chunks: list[Chunk], embedder: FakeEmbedder) -> HybridIndex:
    index = HybridIndex(embedder.name)
    index.add(chunks, embedder.embed([chunk.text for chunk in chunks]))
    return index


def test_vector_search_finds_similar_text(index: HybridIndex, embedder: FakeEmbedder) -> None:
    query = embedder.embed(["flightless birds in Antarctica"])[0]
    assert index.vector_search(query, 2)[0] == 0


def test_vector_search_caps_k_at_index_size(index: HybridIndex, embedder: FakeEmbedder) -> None:
    assert len(index.vector_search(embedder.embed(["planet"])[0], 50)) == len(index)


def test_keyword_search_finds_exact_code(index: HybridIndex) -> None:
    assert index.keyword_search("What does XK42 mean?", 3) == [3]


@pytest.mark.parametrize("query", ["zebra", "what is the", "?!", ""])
def test_keyword_search_without_matches_is_empty(index: HybridIndex, query: str) -> None:
    assert index.keyword_search(query, 3) == []


def test_keyword_search_works_with_a_single_chunk(embedder: FakeEmbedder) -> None:
    index = HybridIndex(embedder.name)
    index.add([Chunk("a.pdf", 1, 0, "solar panels")], embedder.embed(["solar panels"]))
    assert index.keyword_search("solar", 3) == [0]


def test_wordless_chunks_do_not_crash(embedder: FakeEmbedder) -> None:
    index = HybridIndex(embedder.name)
    index.add([Chunk("a.pdf", 1, 0, "***")], embedder.embed(["***"]))
    assert index.keyword_search("solar", 3) == []


def test_empty_index_returns_nothing(embedder: FakeEmbedder) -> None:
    index = HybridIndex(embedder.name)
    assert index.vector_search(embedder.embed(["x"])[0], 3) == []
    assert index.keyword_search("x", 3) == []


def test_adding_a_source_again_replaces_it(index: HybridIndex, embedder: FakeEmbedder) -> None:
    updated = Chunk("animals.pdf", 1, 0, "Giraffes have long necks.")
    index.add([updated], embedder.embed([updated.text]))

    assert index.sources == ["space.pdf", "animals.pdf"]
    assert len(index) == 3
    # Vector rows must still line up with chunks after the removal.
    for row, chunk in enumerate(index.chunks):
        assert index.vector_search(embedder.embed([chunk.text])[0], 1) == [row]


def test_mismatched_lengths_are_rejected(index: HybridIndex, chunks: list[Chunk]) -> None:
    with pytest.raises(ValueError, match="same length"):
        index.add(chunks, np.zeros((1, 256), dtype=np.float32))


def test_save_and_load_round_trip(
    index: HybridIndex, embedder: FakeEmbedder, tmp_path: Path
) -> None:
    index.save(tmp_path / "saved")
    loaded = HybridIndex.load(tmp_path / "saved", embedder.name)

    query = "largest planet"
    vector = embedder.embed([query])[0]
    assert loaded.chunks == index.chunks
    assert loaded.vector_search(vector, 4) == index.vector_search(vector, 4)
    assert loaded.keyword_search(query, 4) == index.keyword_search(query, 4)


def test_load_rejects_another_embedding_model(index: HybridIndex, tmp_path: Path) -> None:
    index.save(tmp_path)
    with pytest.raises(IndexLoadError, match="built with 'fake-embedder'"):
        HybridIndex.load(tmp_path, "other-model")


def test_load_rejects_missing_or_damaged_files(index: HybridIndex, tmp_path: Path) -> None:
    with pytest.raises(IndexLoadError):
        HybridIndex.load(tmp_path / "nowhere", "fake-embedder")

    index.save(tmp_path)
    (tmp_path / CHUNKS_FILE).write_text(json.dumps({"embedding_model": "fake-embedder"}))
    with pytest.raises(IndexLoadError):
        HybridIndex.load(tmp_path, "fake-embedder")


def test_tokenize_drops_case_punctuation_and_stopwords() -> None:
    assert tokenize("What is the Error-Code, XK42?") == ["error", "code", "xk42"]
