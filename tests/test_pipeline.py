import pytest

from docuquery.citations import Citation
from docuquery.config import Settings
from docuquery.ingest import IngestError
from docuquery.llm import RateLimitError
from docuquery.pipeline import AnswerMode, DocuQuery, QuestionError
from docuquery.prompts import NOT_FOUND
from tests.conftest import FakeEmbedder, FakeLLM, make_pdf


class BrokenReranker:
    def score(self, query: str, passages: list[str]) -> list[float]:
        raise RuntimeError("invalid scores")


def pipeline(llm: FakeLLM | None = None, **kwargs) -> DocuQuery:
    app = DocuQuery(Settings(_env_file=None), FakeEmbedder(), llm=llm, **kwargs)
    app.add_document(make_pdf(["Penguins live in Antarctica.", "Jupiter is large."]), "facts.pdf")
    return app


def test_llm_answer_has_citations_passages_and_timings() -> None:
    llm = FakeLLM("They live in Antarctica [facts.pdf, p.1].")
    answer = pipeline(llm).ask("Where do penguins live?", top_k=1)

    assert (answer.mode, answer.model, answer.found) == (AnswerMode.LLM, "fake-llm", True)
    assert answer.citations == [Citation("facts.pdf", 1)]
    assert [item.chunk.page for item in answer.retrieved] == [1]
    assert "Penguins live in Antarctica." in llm.prompt
    assert answer.timings.total >= answer.timings.retrieval > 0
    assert answer.notices == []


def test_refusal_is_reported_as_not_found() -> None:
    answer = pipeline(FakeLLM(NOT_FOUND)).ask("Who won the cup?")

    assert not answer.found
    assert answer.citations == []
    assert answer.notices == []


def test_invented_citation_is_removed_and_reported() -> None:
    answer = pipeline(FakeLLM("Yes [facts.pdf, p.99].")).ask("Penguins?")

    assert answer.text == "Yes."
    assert len(answer.notices) == 2  # removed citation, and no source left


def test_without_llm_passages_are_quoted() -> None:
    answer = pipeline().ask("Where do penguins live?", top_k=1)

    assert (answer.mode, answer.model) == (AnswerMode.EXTRACTIVE, None)
    assert "> Penguins live in Antarctica." in answer.text
    assert answer.citations == [Citation("facts.pdf", 1)]
    assert "No API key" in answer.notices[0]


def test_llm_failure_falls_back_and_says_why() -> None:
    answer = pipeline(FakeLLM(RateLimitError("Limit reached."))).ask("Penguins?")

    assert answer.mode is AnswerMode.EXTRACTIVE
    assert answer.notices[0].startswith("Limit reached.")


def test_reranker_failure_still_answers() -> None:
    answer = pipeline(reranker=BrokenReranker()).ask("Penguins?", rerank=True)

    assert answer.retrieved
    assert "Re-ranking is unavailable" in answer.notices[0]


def test_unanswerable_requests_give_clear_errors() -> None:
    with pytest.raises(QuestionError, match="enter a question"):
        pipeline().ask("  ")
    with pytest.raises(QuestionError, match="Add a document"):
        DocuQuery(Settings(_env_file=None), FakeEmbedder()).ask("Anything?")


def test_bad_document_leaves_the_collection_unchanged() -> None:
    app = pipeline()
    with pytest.raises(IngestError):
        app.add_document(b"junk", "junk.pdf")
    assert app.index.sources == ["facts.pdf"]


def test_small_chunk_size_works_with_default_overlap() -> None:
    app = pipeline()
    assert app.add_document(make_pdf(["word " * 100]), "long.pdf", chunk_size=100) > 1
