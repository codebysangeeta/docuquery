"""Text embedding behind a small interface, so tests can use a fast fake."""

import hashlib
from collections import OrderedDict
from functools import cached_property
from threading import Lock
from typing import TYPE_CHECKING, Protocol

import numpy as np

from docuquery.torch_utils import realign_parameters

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class Embedder(Protocol):
    """Anything that maps texts to L2-normalised float32 vectors, one row per text."""

    @property
    def name(self) -> str: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Sentence-transformers embedder that loads its model on first use."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name

    @property
    def name(self) -> str:
        return self._model_name

    @cached_property
    def _model(self) -> "SentenceTransformer":
        from sentence_transformers import SentenceTransformer  # slow import, so deferred

        model = SentenceTransformer(self._model_name, device="cpu")
        realign_parameters(model)
        return model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts as unit vectors, so inner product equals cosine similarity."""
        vectors = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class CachingEmbedder:
    """Remembers the vectors of recently embedded documents.

    Visitors who pick the same sample documents then share one computation. Only a hash of the
    text is kept with the vectors, and single texts (questions) are not cached.
    """

    def __init__(self, embedder: Embedder, max_documents: int = 12) -> None:
        self._embedder = embedder
        self._max_documents = max_documents
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = Lock()

    @property
    def name(self) -> str:
        return self._embedder.name

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed texts, reusing the result if this exact list was embedded recently."""
        if len(texts) < 2:
            return self._embedder.embed(texts)
        key = hashlib.sha256("\0".join(texts).encode()).hexdigest()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        vectors = self._embedder.embed(texts)
        with self._lock:
            self._cache[key] = vectors
            if len(self._cache) > self._max_documents:
                self._cache.popitem(last=False)
        return vectors
