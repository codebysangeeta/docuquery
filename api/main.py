"""FastAPI service: one in-memory document collection for local use.

There is no authentication, so do not expose it to the internet as it is.
"""

from functools import lru_cache
from threading import Lock
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile

from api.schemas import (
    AskRequest,
    AskResponse,
    DocumentError,
    HealthResponse,
    IngestedDocument,
    IngestResponse,
)
from docuquery import __version__
from docuquery.config import get_settings
from docuquery.ingest import IngestError
from docuquery.pipeline import DocuQuery, QuestionError, create_pipeline

MAX_FILE_BYTES = 20 * 1024 * 1024

app = FastAPI(title="DocuQuery API", version=__version__)
_lock = Lock()  # requests run in threads, and the index must not change during a search


@lru_cache
def get_pipeline() -> DocuQuery:
    """Return the shared pipeline, created on first use."""
    return create_pipeline(get_settings())


Pipeline = Annotated[DocuQuery, Depends(get_pipeline)]


@app.get("/health")
def health(pipeline: Pipeline) -> HealthResponse:
    """Report that the service is up and what it has indexed."""
    return HealthResponse(status="ok", documents=pipeline.index.sources, chunks=len(pipeline.index))


@app.post("/ingest")
def ingest(pipeline: Pipeline, files: Annotated[list[UploadFile], File()]) -> IngestResponse:
    """Index PDFs. Bad files are reported without stopping the good ones."""
    ingested: list[IngestedDocument] = []
    failed: list[DocumentError] = []
    for file in files:
        name = file.filename or "document.pdf"
        try:
            data = file.file.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise IngestError(f"'{name}' is larger than 20 MB.")
            with _lock:
                chunks = pipeline.add_document(data, name)
            ingested.append(IngestedDocument(source=name, chunks=chunks))
        except IngestError as error:
            failed.append(DocumentError(source=name, message=str(error)))
    if not ingested:
        raise HTTPException(422, " ".join(item.message for item in failed))
    return IngestResponse(ingested=ingested, failed=failed)


@app.post("/ask")
def ask(pipeline: Pipeline, request: AskRequest) -> AskResponse:
    """Answer a question from the indexed documents."""
    try:
        with _lock:
            answer = pipeline.ask(request.question, request.top_k, request.mode, request.rerank)
    except QuestionError as error:
        raise HTTPException(400, str(error)) from error
    return AskResponse.from_answer(answer)
