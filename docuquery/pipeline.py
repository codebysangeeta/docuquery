"""The whole question-answering flow: ingest documents, then ask about them."""

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from time import perf_counter

from docuquery.citations import Citation, check_citations
from docuquery.config import Settings
from docuquery.embeddings import CachingEmbedder, Embedder, SentenceTransformerEmbedder
from docuquery.index import HybridIndex
from docuquery.ingest import ingest_bytes
from docuquery.llm import LLM, LLMError, create_llm, extractive_answer
from docuquery.prompts import NOT_FOUND, SYSTEM_PROMPT, build_prompt
from docuquery.retriever import (
    CrossEncoderReranker,
    Reranker,
    RetrievedChunk,
    Retriever,
    SearchMode,
)

logger = logging.getLogger(__name__)


class QuestionError(ValueError):
    """The question cannot be processed; the message is safe to show to users."""


class AnswerMode(StrEnum):
    """How an answer was produced."""

    LLM = "llm"
    EXTRACTIVE = "extractive"


@dataclass(frozen=True, slots=True)
class Timings:
    """Seconds spent in each step."""

    retrieval: float
    generation: float

    @property
    def total(self) -> float:
        return self.retrieval + self.generation


@dataclass(frozen=True, slots=True)
class Answer:
    """An answer with everything needed to check it.

    ``found`` is False when the LLM reports that the documents do not hold the answer.
    ``notices`` are messages for the user, such as why the fallback was used.
    """

    text: str
    mode: AnswerMode
    model: str | None
    found: bool
    citations: list[Citation]
    retrieved: list[RetrievedChunk]
    timings: Timings
    notices: list[str] = field(default_factory=list)


class DocuQuery:
    """Holds one document collection and answers questions about it.

    Models are passed in, so several collections can share them.
    """

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        reranker: Reranker | None = None,
        llm: LLM | None = None,
        index: HybridIndex | None = None,
    ) -> None:
        self.settings = settings
        self.index = index if index is not None else HybridIndex(embedder.name)
        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self._retriever = Retriever(self.index, embedder, reranker, settings.candidate_k)

    def add_document(self, data: bytes, source: str, chunk_size: int | None = None) -> int:
        """Index one PDF and return its number of chunks. Raises ``IngestError`` if unusable."""
        size = chunk_size or self.settings.chunk_size
        overlap = min(self.settings.chunk_overlap, size // 2)
        chunks = ingest_bytes(data, source, size, overlap)
        self.index.add(chunks, self._embedder.embed([chunk.text for chunk in chunks]))
        return len(chunks)

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        mode: SearchMode = SearchMode.HYBRID,
        rerank: bool | None = None,
    ) -> Answer:
        """Answer a question from the indexed documents; unset options come from the settings."""
        question = question.strip()
        if not question:
            raise QuestionError("Please enter a question.")
        if not len(self.index):
            raise QuestionError("Add a document before asking a question.")

        notices: list[str] = []
        start = perf_counter()
        retrieved = self._retrieve(
            question,
            self.settings.top_k if top_k is None else top_k,
            mode,
            self.settings.use_reranker if rerank is None else rerank,
            notices,
        )
        retrieved_at = perf_counter()
        reply = self._generate(question, retrieved, notices)
        timings = Timings(retrieved_at - start, perf_counter() - retrieved_at)

        if reply is None:
            return self._extractive(retrieved, timings, notices)
        return self._grounded(reply, retrieved, timings, notices)

    def _retrieve(
        self, question: str, top_k: int, mode: SearchMode, rerank: bool, notices: list[str]
    ) -> list[RetrievedChunk]:
        if rerank and self._reranker is not None:
            try:
                return self._retriever.retrieve(question, top_k, mode, rerank=True)
            except (RuntimeError, OSError):  # model failed to run or to download
                logger.exception("Re-ranking failed")
                notices.append("Re-ranking is unavailable, so results are not re-ranked.")
        return self._retriever.retrieve(question, top_k, mode)

    def _generate(
        self, question: str, retrieved: list[RetrievedChunk], notices: list[str]
    ) -> str | None:
        """Return the LLM's reply, or ``None`` if the extractive fallback is needed."""
        if self._llm is None:
            notices.append("No API key is set, so matching passages are shown instead.")
            return None
        try:
            return self._llm.generate(SYSTEM_PROMPT, build_prompt(question, retrieved))
        except LLMError as error:
            notices.append(f"{error} Matching passages are shown instead.")
            return None

    def _extractive(
        self, retrieved: list[RetrievedChunk], timings: Timings, notices: list[str]
    ) -> Answer:
        pages = dict.fromkeys(Citation(item.chunk.source, item.chunk.page) for item in retrieved)
        return Answer(
            text=extractive_answer(retrieved),
            mode=AnswerMode.EXTRACTIVE,
            model=None,
            found=True,
            citations=list(pages),
            retrieved=retrieved,
            timings=timings,
            notices=notices,
        )

    def _grounded(
        self, reply: str, retrieved: list[RetrievedChunk], timings: Timings, notices: list[str]
    ) -> Answer:
        text, citations, removed = check_citations(reply, retrieved)
        found = not text.startswith(NOT_FOUND)
        if removed:
            notices.append("A citation that matched no retrieved passage was removed.")
        if found and not citations:
            notices.append("This answer cites no source, so check it against the passages.")
        return Answer(
            text=text,
            mode=AnswerMode.LLM,
            model=self._llm.name if self._llm else None,
            found=found,
            citations=citations if found else [],
            retrieved=retrieved,
            timings=timings,
            notices=notices,
        )


@dataclass(frozen=True, slots=True)
class Models:
    """The models a pipeline needs. They hold no documents, so one set can be shared."""

    embedder: Embedder
    reranker: Reranker | None
    llm: LLM | None


def load_models(settings: Settings) -> Models:
    """Set up the real models; their weights load on first use."""
    return Models(
        CachingEmbedder(SentenceTransformerEmbedder(settings.embedding_model)),
        CrossEncoderReranker(settings.reranker_model),
        create_llm(settings),
    )


def create_pipeline(settings: Settings, models: Models | None = None) -> DocuQuery:
    """Build an empty pipeline, reusing ``models`` if given."""
    models = models or load_models(settings)
    return DocuQuery(settings, models.embedder, models.reranker, models.llm)
