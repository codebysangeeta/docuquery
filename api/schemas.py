"""Request and response bodies of the API."""

from typing import Self

from pydantic import BaseModel, Field

from docuquery.pipeline import Answer, AnswerMode
from docuquery.retriever import SearchMode


class HealthResponse(BaseModel):
    status: str
    documents: list[str]
    chunks: int


class IngestedDocument(BaseModel):
    source: str
    chunks: int


class DocumentError(BaseModel):
    source: str
    message: str


class IngestResponse(BaseModel):
    ingested: list[IngestedDocument]
    failed: list[DocumentError]


class AskRequest(BaseModel):
    question: str = Field(max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    mode: SearchMode = SearchMode.HYBRID
    rerank: bool | None = None


class CitationOut(BaseModel):
    source: str
    page: int


class PassageOut(CitationOut):
    text: str
    score: float


class AskResponse(BaseModel):
    answer: str
    found: bool
    mode: AnswerMode
    model: str | None
    citations: list[CitationOut]
    passages: list[PassageOut]
    notices: list[str]
    seconds: float

    @classmethod
    def from_answer(cls, answer: Answer) -> Self:
        """Convert a pipeline answer into its JSON shape."""
        return cls(
            answer=answer.text,
            found=answer.found,
            mode=answer.mode,
            model=answer.model,
            citations=[CitationOut(source=c.source, page=c.page) for c in answer.citations],
            passages=[
                PassageOut(
                    source=item.chunk.source,
                    page=item.chunk.page,
                    text=item.chunk.text,
                    score=item.score,
                )
                for item in answer.retrieved
            ],
            notices=answer.notices,
            seconds=round(answer.timings.total, 3),
        )
