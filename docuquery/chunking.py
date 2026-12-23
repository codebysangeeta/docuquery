"""Recursive, size-bounded text chunking with overlap."""

SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks of at most ``chunk_size`` characters.

    Text is cut at the most natural boundary that fits (paragraph, line, sentence, word).
    Each chunk after the first starts with up to ``chunk_overlap`` characters from the end
    of the previous one, so facts that straddle a boundary stay findable.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")

    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # Reserve room for the overlap prefix so the final chunk never exceeds chunk_size.
    body_size = chunk_size - chunk_overlap
    bodies = _merge(_split_recursive(text, body_size, SEPARATORS), body_size)
    chunks = [bodies[0]]
    for previous, body in zip(bodies, bodies[1:], strict=False):
        chunks.append(_tail(previous, chunk_overlap) + body)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def _split_recursive(text: str, max_size: int, separators: tuple[str, ...]) -> list[str]:
    """Break text into pieces of at most ``max_size``, trying coarse separators first."""
    if len(text) <= max_size:
        return [text]
    if not separators:
        return [text[i : i + max_size] for i in range(0, len(text), max_size)]

    separator, *finer = separators
    parts = text.split(separator)
    # Keep the separator on the left-hand piece so that joining the pieces restores the text.
    pieces = [part + separator for part in parts[:-1]] + [parts[-1]]
    return [
        small for piece in pieces if piece for small in _split_recursive(piece, max_size, (*finer,))
    ]


def _merge(pieces: list[str], max_size: int) -> list[str]:
    """Greedily join neighbouring pieces without exceeding ``max_size``."""
    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + len(piece) <= max_size:
            merged[-1] += piece
        else:
            merged.append(piece)
    return merged


def _tail(text: str, size: int) -> str:
    """Return up to ``size`` trailing characters, starting at a word boundary if possible."""
    if size == 0:
        return ""
    if len(text) <= size:
        return text
    tail = text[-size:]
    if text[-size - 1].isspace():
        return tail
    _, space, rest = tail.partition(" ")
    return rest if space else tail
