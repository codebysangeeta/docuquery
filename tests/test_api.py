from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api import main
from docuquery.config import Settings
from docuquery.pipeline import DocuQuery
from tests.conftest import FakeEmbedder, FakeLLM, make_pdf


@pytest.fixture
def client() -> Iterator[TestClient]:
    llm = FakeLLM("In Antarctica [facts.pdf, p.1].")
    pipeline = DocuQuery(Settings(_env_file=None), FakeEmbedder(), llm=llm)
    main.app.dependency_overrides[main.get_pipeline] = lambda: pipeline
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def pdf(name: str, data: bytes) -> tuple[str, tuple[str, bytes, str]]:
    return ("files", (name, data, "application/pdf"))


FACTS = pdf("facts.pdf", make_pdf(["Penguins live in Antarctica."]))


def test_ingest_ask_and_health(client: TestClient) -> None:
    assert client.post("/ingest", files=[FACTS]).json() == {
        "ingested": [{"source": "facts.pdf", "chunks": 1}],
        "failed": [],
    }

    body = client.post("/ask", json={"question": "Where do penguins live?"}).json()
    assert body["citations"] == [{"source": "facts.pdf", "page": 1}]
    assert body["passages"][0]["text"] == "Penguins live in Antarctica."
    assert (body["mode"], body["found"]) == ("llm", True)

    assert client.get("/health").json() == {
        "status": "ok",
        "documents": ["facts.pdf"],
        "chunks": 1,
    }


def test_good_files_survive_a_bad_one(client: TestClient) -> None:
    body = client.post("/ingest", files=[pdf("bad.pdf", b"junk"), FACTS]).json()

    assert [item["source"] for item in body["ingested"]] == ["facts.pdf"]
    assert "could not be read" in body["failed"][0]["message"]


def test_only_bad_files_is_an_error(client: TestClient) -> None:
    response = client.post("/ingest", files=[pdf("scan.pdf", make_pdf([""]))])

    assert response.status_code == 422
    assert "no extractable text" in response.json()["detail"]


def test_oversized_file_is_rejected(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "MAX_FILE_BYTES", 10)
    assert "larger than" in client.post("/ingest", files=[FACTS]).json()["detail"]


def test_asking_without_documents_is_an_error(client: TestClient) -> None:
    response = client.post("/ask", json={"question": "Anything?"})

    assert response.status_code == 400
    assert "Add a document" in response.json()["detail"]


def test_invalid_options_are_rejected(client: TestClient) -> None:
    assert client.post("/ask", json={"question": "Hi", "top_k": 0}).status_code == 422
