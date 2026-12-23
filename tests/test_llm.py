from types import SimpleNamespace

import pytest
from google.genai import errors

from docuquery.config import Settings
from docuquery.ingest import Chunk
from docuquery.llm import GeminiLLM, LLMError, RateLimitError, create_llm, extractive_answer
from docuquery.retriever import RetrievedChunk


def gemini(result: str | None | Exception) -> GeminiLLM:
    """A provider whose client returns, or raises, a fixed result."""

    def generate_content(**_: object) -> SimpleNamespace:
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(text=result)

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return GeminiLLM("key", "test-model", client=client)  # type: ignore[arg-type]


def api_error(code: int, message: str = "details") -> errors.APIError:
    return errors.APIError(code, {"error": {"message": message, "status": "STATUS"}})


def test_returns_stripped_text() -> None:
    assert gemini("  Hello \n").generate("system", "prompt") == "Hello"


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (api_error(400, "API key not valid."), "rejected the API key"),
        (api_error(403), "rejected the API key"),
        (api_error(404), "'test-model' was not found"),
        (api_error(503), "overloaded"),
        (api_error(400), "error 400"),
        (TimeoutError(), "could not be reached"),
        (None, "empty answer"),
    ],
)
def test_failures_become_clear_errors(failure: Exception | None, message: str) -> None:
    with pytest.raises(LLMError, match=message):
        gemini(failure).generate("system", "prompt")


def test_rate_limit_has_its_own_error() -> None:
    with pytest.raises(RateLimitError, match="usage limit"):
        gemini(api_error(429)).generate("system", "prompt")


@pytest.mark.parametrize("key", ["", "  "])
def test_blank_key_means_no_llm(monkeypatch: pytest.MonkeyPatch, key: str) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", key)
    assert create_llm(Settings(_env_file=None)) is None


def test_key_creates_gemini_and_stays_out_of_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "top-secret")
    settings = Settings(_env_file=None)
    llm = create_llm(settings)

    assert llm is not None and llm.name == settings.gemini_model
    assert "top-secret" not in repr(settings)


def test_extractive_answer_quotes_every_line_and_cites() -> None:
    text = extractive_answer([RetrievedChunk(Chunk("a.pdf", 2, 0, "one\ntwo"), 1.0)])
    assert "> one\n> two\n\n[a.pdf, p.2]" in text
