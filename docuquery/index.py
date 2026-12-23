"""In-memory hybrid index: FAISS for meaning, BM25 for exact words."""

import json
import re
from pathlib import Path
from typing import Self

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from docuquery.ingest import Chunk

VECTORS_FILE = "vectors.faiss"
CHUNKS_FILE = "chunks.json"

STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its of on or that "
    "the their there these they this to was were what when where which who why will with".split()
)


class IndexLoadError(RuntimeError):
    """A saved index is missing, damaged, or was built with another embedding model."""


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stopwords, for keyword search."""
    return [token for token in re.findall(r"\w+", text.lower()) if token not in STOPWORDS]


class HybridIndex:
    """Stores chunks with their vectors and keyword statistics.

    Row ``i`` of the FAISS index, the BM25 corpus and ``chunks`` always describe the same chunk.
    Search methods return those row numbers, best match first.
    """

    def __init__(self, embedding_model: str) -> None:
        self.embedding_model = embedding_model
        self.chunks: list[Chunk] = []
        self._vectors: faiss.IndexFlatIP | None = None
        self._tokens: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> list[str]:
        """Names of the indexed documents, in the order they were added."""
        return list(dict.fromkeys(chunk.source for chunk in self.chunks))

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks, replacing any already indexed from the same source files."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        vectors = np.asarray(embeddings, dtype=np.float32)
        if self._vectors is not None and self._vectors.d != vectors.shape[1]:
            raise ValueError("embedding dimension does not match the index")

        self._drop_sources({chunk.source for chunk in chunks})
        if self._vectors is None:
            self._vectors = faiss.IndexFlatIP(vectors.shape[1])
        self._vectors.add(vectors)
        self.chunks.extend(chunks)
        self._rebuild_keywords()

    def vector_search(self, query_embedding: np.ndarray, k: int) -> list[int]:
        """Rows with the highest cosine similarity to the query."""
        if self._vectors is None or not self.chunks:
            return []
        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        _, rows = self._vectors.search(query, min(k, len(self.chunks)))
        return [int(row) for row in rows[0] if row >= 0]

    def keyword_search(self, query: str, k: int) -> list[int]:
        """Rows with the highest BM25 score that share at least one word with the query."""
        terms = set(tokenize(query))
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(sorted(terms))
        # Check overlap directly: BM25 scores can be zero or negative for very common words.
        matches = [row for row, tokens in enumerate(self._tokens) if terms.intersection(tokens)]
        return sorted(matches, key=lambda row: -scores[row])[:k]

    def save(self, directory: Path) -> None:
        """Write the index to a directory, creating it if needed."""
        if self._vectors is None:
            raise ValueError("cannot save an empty index")
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._vectors, str(directory / VECTORS_FILE))
        payload = {
            "embedding_model": self.embedding_model,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        (directory / CHUNKS_FILE).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, embedding_model: str) -> Self:
        """Read an index written by ``save``, checking that it fits the embedding model."""
        try:
            payload = json.loads((directory / CHUNKS_FILE).read_text(encoding="utf-8"))
            vectors = faiss.read_index(str(directory / VECTORS_FILE))
            saved_model = payload["embedding_model"]
            chunks = [Chunk(**item) for item in payload["chunks"]]
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
            raise IndexLoadError(f"No usable index in '{directory}'.") from error

        if saved_model != embedding_model:
            raise IndexLoadError(f"Index was built with '{saved_model}', not '{embedding_model}'.")
        if vectors.ntotal != len(chunks):
            raise IndexLoadError(f"Index in '{directory}' is inconsistent; rebuild it.")

        index = cls(embedding_model)
        index.chunks = chunks
        index._vectors = vectors
        index._rebuild_keywords()
        return index

    def _drop_sources(self, sources: set[str]) -> None:
        rows = [row for row, chunk in enumerate(self.chunks) if chunk.source in sources]
        if not rows or self._vectors is None:
            return
        # A flat FAISS index closes the gaps in order, just like filtering the list does.
        self._vectors.remove_ids(np.asarray(rows, dtype=np.int64))
        self.chunks = [chunk for chunk in self.chunks if chunk.source not in sources]

    def _rebuild_keywords(self) -> None:
        self._tokens = [tokenize(chunk.text) for chunk in self.chunks]
        # BM25Okapi divides by zero when the corpus contains no words at all.
        self._bm25 = BM25Okapi(self._tokens) if any(self._tokens) else None
