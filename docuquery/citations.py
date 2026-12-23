"""Check the citations in an answer against the passages it was given."""

import re
from dataclasses import dataclass

from docuquery.retriever import RetrievedChunk

_CITATION_SHAPE = re.compile(r"\s?\[[^\[\]\n]+, p\.\s?\d+\]")


@dataclass(frozen=True, slots=True)
class Citation:
    """A document page that an answer cites."""

    source: str
    page: int


def check_citations(
    answer: str, retrieved: list[RetrievedChunk]
) -> tuple[str, list[Citation], bool]:
    """Remove citations of passages that were never retrieved.

    Returns the cleaned answer, its valid citations in order of appearance, and whether anything
    was removed. Labels are matched literally, so unusual file names are handled too.
    """
    known = {item.chunk.citation: item.chunk for item in retrieved}
    removed = False

    def keep_known(match: re.Match[str]) -> str:
        nonlocal removed
        # endswith() covers names with brackets, where only the tail looks like a citation.
        if any(answer[: match.end()].endswith(label) for label in known):
            return match.group()
        removed = True
        return ""

    cleaned = _CITATION_SHAPE.sub(keep_known, answer)
    found = sorted((cleaned.index(label), label) for label in known if label in cleaned)
    citations = [Citation(known[label].source, known[label].page) for _, label in found]
    return cleaned, citations, removed
