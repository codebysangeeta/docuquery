"""Turn PDFs into page-aware chunks."""

import re
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

from docuquery.chunking import split_text


class IngestError(ValueError):
    """A document could not be ingested; the message is safe to show to users."""


@dataclass(frozen=True, slots=True)
class Page:
    """Text of one PDF page. ``number`` is 1-based, matching PDF viewers."""

    source: str
    number: int
    text: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable passage and where it came from."""

    source: str
    page: int
    position: int
    text: str

    @property
    def citation(self) -> str:
        """Citation label, for example ``[report.pdf, p.4]``."""
        return f"[{self.source}, p.{self.page}]"

    def to_dict(self) -> dict[str, str | int]:
        """Return a JSON-serialisable representation."""
        return asdict(self)


def ingest_file(path: Path, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Read a PDF from disk and split it into chunks."""
    return ingest_bytes(path.read_bytes(), path.name, chunk_size, chunk_overlap)


def ingest_bytes(data: bytes, source: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split an in-memory PDF (such as an upload) into chunks."""
    return chunk_pages(extract_pages(data, source), chunk_size, chunk_overlap)


def extract_pages(data: bytes, source: str) -> list[Page]:
    """Extract the non-empty pages of a PDF, raising ``IngestError`` if there are none."""
    if not data:
        raise IngestError(f"'{source}' is empty.")
    try:
        reader = PdfReader(BytesIO(data))
        # Many PDFs are encrypted with a blank password and open normally in viewers.
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestError(f"'{source}' is password-protected. Remove the password first.")
        texts = [clean_text(page.extract_text() or "") for page in reader.pages]
    except IngestError:
        raise
    except Exception as error:  # pypdf raises many different types for malformed files
        raise IngestError(f"'{source}' could not be read as a PDF.") from error

    pages = [Page(source, number, text) for number, text in enumerate(texts, start=1) if text]
    if not pages:
        raise IngestError(
            f"'{source}' has no extractable text. It may be a scanned PDF, which needs OCR first."
        )
    return pages


def chunk_pages(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Chunk each page separately so that every chunk has exactly one page number."""
    return [
        Chunk(source=page.source, page=page.number, position=position, text=text)
        for page in pages
        for position, text in enumerate(split_text(page.text, chunk_size, chunk_overlap))
    ]


def clean_text(text: str) -> str:
    """Normalise the whitespace noise that PDF extraction leaves behind."""
    text = text.replace("\x00", "").replace("\u00ad", "")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
