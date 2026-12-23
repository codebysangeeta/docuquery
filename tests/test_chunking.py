import pytest

from docuquery.chunking import split_text

PROSE = "\n\n".join(
    " ".join(f"Sentence {p}-{s} has a few ordinary words." for s in range(12)) for p in range(6)
)


def test_short_text_is_one_chunk() -> None:
    assert split_text("  Hello world.  ", 100, 10) == ["Hello world."]


def test_blank_text_gives_no_chunks() -> None:
    assert split_text(" \n ", 100, 10) == []


@pytest.mark.parametrize(("size", "overlap"), [(100, 0), (200, 50), (900, 150)])
def test_chunks_respect_size_and_keep_every_word(size: int, overlap: int) -> None:
    chunks = split_text(PROSE, size, overlap)

    assert all(0 < len(chunk) <= size for chunk in chunks)
    assert set(PROSE.split()) <= set(" ".join(chunks).split())


def test_extreme_overlap_still_respects_size() -> None:
    assert all(len(chunk) <= 100 for chunk in split_text(PROSE, 100, 99))


def test_no_overlap_preserves_text_exactly_once() -> None:
    assert " ".join(split_text(PROSE, 200, 0)).split() == PROSE.split()


def test_consecutive_chunks_overlap() -> None:
    chunks = split_text(PROSE, 200, 50)

    for previous, current in zip(chunks, chunks[1:], strict=False):
        assert previous.endswith(current[:20]) or current[:20] in previous


def test_prefers_paragraph_boundaries() -> None:
    first, second = "a" * 60, "b" * 60
    assert split_text(f"{first}\n\n{second}", 100, 0) == [first, second]


def test_unbroken_text_is_hard_split() -> None:
    chunks = split_text("x" * 250, 100, 0)
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_settings_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        split_text("text", size, overlap)
