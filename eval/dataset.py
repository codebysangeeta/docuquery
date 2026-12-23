"""The evaluation questions."""

import json
from dataclasses import dataclass
from pathlib import Path

DATASET_PATH = Path(__file__).parent / "dataset.jsonl"


@dataclass(frozen=True, slots=True)
class Item:
    """One question. ``answer`` and ``source`` are None if the documents hold no answer.

    ``pages`` lists every page that answers the question on its own, and ``evidence`` is a quote
    from one of them, so that the labels can be checked automatically.
    """

    id: int
    question: str
    answer: str | None
    source: str | None
    pages: list[int]
    evidence: str | None

    @property
    def answerable(self) -> bool:
        return self.answer is not None


def load_dataset(path: Path = DATASET_PATH) -> list[Item]:
    """Read the questions from a JSON Lines file."""
    return [Item(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
