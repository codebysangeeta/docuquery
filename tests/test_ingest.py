from io import BytesIO
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from docuquery.ingest import IngestError, clean_text, extract_pages, ingest_bytes, ingest_file
from tests.conftest import make_pdf


def encrypt(data: bytes, password: str) -> bytes:
    writer = PdfWriter(clone_from=PdfReader(BytesIO(data)))
    writer.encrypt(user_password=password, owner_password="owner", algorithm="RC4-128")
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_page_numbers_survive_blank_pages() -> None:
    pages = extract_pages(make_pdf(["First page", "", "Third page"]), "doc.pdf")
    assert [(page.number, page.text) for page in pages] == [(1, "First page"), (3, "Third page")]


def test_chunks_carry_source_page_and_citation(tmp_path: Path) -> None:
    path = tmp_path / "report.pdf"
    path.write_bytes(make_pdf(["Alpha", "Beta"]))

    chunks = ingest_file(path, 100, 10)

    assert [chunk.citation for chunk in chunks] == ["[report.pdf, p.1]", "[report.pdf, p.2]"]


def test_long_page_gives_several_chunks_with_one_page_number() -> None:
    chunks = ingest_bytes(make_pdf(["word " * 100]), "doc.pdf", 100, 20)

    assert len(chunks) > 1
    assert {chunk.page for chunk in chunks} == {1}
    assert [chunk.position for chunk in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"", "is empty"),
        (b"this is not a pdf", "could not be read"),
        (make_pdf(["", ""]), "no extractable text"),
        (encrypt(make_pdf(["Secret"]), "hunter2"), "password-protected"),
    ],
)
def test_bad_files_give_clear_errors(data: bytes, message: str) -> None:
    with pytest.raises(IngestError, match=message):
        extract_pages(data, "bad.pdf")


def test_blank_password_pdf_is_readable() -> None:
    pages = extract_pages(encrypt(make_pdf(["Open text"]), ""), "doc.pdf")
    assert pages[0].text == "Open text"


def test_clean_text_normalises_whitespace() -> None:
    assert clean_text("a\t  b \n c\n\n\n\nd\x00") == "a b\nc\n\nd"
