from pathlib import Path

import pytest

from docuquery.ingest import Chunk, extract_pages
from docuquery.llm import RateLimitError
from docuquery.retriever import RetrievedChunk
from eval import cached_llm
from eval.cached_llm import CachedLLM
from eval.dataset import Item, load_dataset
from eval.judge import Verdict, parse_verdict
from eval.metrics import first_hit, hit_rate, mean_reciprocal_rank
from eval.report import Record, summary_table
from tests.conftest import FakeLLM

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_docs"


def test_dataset_labels_match_the_documents() -> None:
    items = load_dataset()
    pages = {
        (path.name, page.number): " ".join(page.text.split())
        for path in SAMPLE_DIR.glob("*.pdf")
        for page in extract_pages(path.read_bytes(), path.name)
    }

    assert 30 <= len(items) <= 50
    assert len({item.question for item in items}) == len(items)
    for item in items:
        if item.answerable:
            texts = [pages[item.source, number] for number in item.pages]
            assert any(item.evidence in text for text in texts), item
        else:
            assert not item.pages and item.source is None, item


def test_first_hit_needs_the_right_file_and_page() -> None:
    item = Item(1, "q", "a", "a.pdf", [2, 3], "e")
    places = [("b.pdf", 2), ("a.pdf", 1), ("a.pdf", 3)]
    results = [RetrievedChunk(Chunk(name, page, 0, "t"), 1.0) for name, page in places]

    assert first_hit(item, results) == 3
    assert first_hit(item, results[:2]) is None


def test_ranking_metrics() -> None:
    ranks = [1, 4, None, 2]
    assert hit_rate(ranks, 3) == 0.5
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.25 + 0 + 0.5) / 4)


def test_parse_verdict() -> None:
    fenced = '```json\n{"claims": 4, "supported": 3, "correctness": "partial"}\n```'
    assert parse_verdict(fenced) == Verdict(0.75, 0.5)
    assert parse_verdict('{"claims": 0, "supported": 0, "correctness": "incorrect"}') == Verdict(
        None, 0.0
    )


@pytest.mark.parametrize(
    "text", ["Looks good!", '{"claims": 1, "supported": 2, "correctness": "correct"}']
)
def test_bad_verdicts_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_verdict(text)


def test_replies_are_saved_and_reused(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "replies.jsonl"
    first = CachedLLM(FakeLLM("hello"), path).generate("system", "prompt")

    resumed = CachedLLM(FakeLLM(AssertionError("must not be called")), path)
    assert resumed.generate("system", "prompt") == first


def test_persistent_rate_limit_is_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []
    monkeypatch.setattr(cached_llm.time, "sleep", waits.append)
    with pytest.raises(RateLimitError):
        CachedLLM(FakeLLM(RateLimitError("limit")), tmp_path / "c.jsonl").generate("s", "p")
    assert waits == list(cached_llm.RETRY_WAITS)


def test_summary_table() -> None:
    records = [
        Record("A", 1, "q", True, 1, 0.5, "x", True, 1.5, 1.0, 0.5),
        Record("A", 2, "q", True, None, 0.5, "no", False, 1.5, None, 0.0),
        Record("A", 3, "q", False, None, 0.5, "no", False, 1.5),
    ]
    row = summary_table(records, 5).splitlines()[-1]
    assert row == (
        "| A | 50% | 50% | 50% | 0.50 | 100% | 25% | 1/2 | 1/1 | 0.50 s | 2.0 s | 2.0 s |"
    )
