"""Shared fakes and helpers. No test downloads a model or uses the network."""

import re
import zlib

import numpy as np
import pytest

from docuquery.ingest import Chunk


class FakeEmbedder:
    """Deterministic bag-of-words embedder: texts sharing words get similar vectors."""

    name = "fake-embedder"
    dimension = 256

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dimension] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-9)


class FakeLLM:
    """Replies with fixed text, or raises, and remembers the last prompt."""

    name = "fake-llm"

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.prompt = ""

    def generate(self, system: str, prompt: str) -> str:
        self.prompt = prompt
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def chunks() -> list[Chunk]:
    return [
        Chunk("animals.pdf", 1, 0, "Penguins are flightless birds living in Antarctica."),
        Chunk("animals.pdf", 2, 0, "Elephants are the largest land mammals."),
        Chunk("space.pdf", 1, 0, "Jupiter is the largest planet in the solar system."),
        Chunk("space.pdf", 3, 0, "Error code XK42 means the telescope lost tracking."),
    ]


def make_pdf(page_texts: list[str]) -> bytes:
    """Build a minimal PDF with one line of text per page; "" gives a page without text."""
    count = len(page_texts)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(page_texts):
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    pdf, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    pdf += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    return pdf.encode("latin-1")
