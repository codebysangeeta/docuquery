from docuquery.citations import Citation, check_citations
from docuquery.ingest import Chunk
from docuquery.retriever import RetrievedChunk


def passages(*pages: tuple[str, int]) -> list[RetrievedChunk]:
    return [RetrievedChunk(Chunk(source, page, 0, "text"), 1.0) for source, page in pages]


def test_keeps_valid_citations_in_order_without_repeats() -> None:
    answer = "B [b.pdf, p.2]. A [a.pdf, p.1]. B again [b.pdf, p.2]."
    text, citations, removed = check_citations(answer, passages(("a.pdf", 1), ("b.pdf", 2)))

    assert text == answer
    assert citations == [Citation("b.pdf", 2), Citation("a.pdf", 1)]
    assert not removed


def test_removes_invented_page_and_file() -> None:
    answer = "True [a.pdf, p.1] [a.pdf, p.11]. False [ghost.pdf, p.1]."
    text, citations, removed = check_citations(answer, passages(("a.pdf", 1)))

    assert text == "True [a.pdf, p.1]. False."
    assert citations == [Citation("a.pdf", 1)]
    assert removed


def test_file_names_with_brackets_and_commas() -> None:
    answer = "Yes [notes [v2], final.pdf, p.3]."
    text, citations, removed = check_citations(answer, passages(("notes [v2], final.pdf", 3)))

    assert (text, removed) == (answer, False)
    assert citations == [Citation("notes [v2], final.pdf", 3)]


def test_other_brackets_are_left_alone() -> None:
    answer = "See [1] and [emphasis added]."
    assert check_citations(answer, passages(("a.pdf", 1))) == (answer, [], False)
