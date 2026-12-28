"""Source positions are half-open offsets in the original, unmodified document."""
from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import chain


_SENTENCE_END = re.compile(r"(?:[。！？!?；;\n]+|(?<!\d)\.(?=\s|$))[”’」』]*\n*")


def sentence_ends(text: str) -> Iterator[int]:
    return (match.end() for match in _SENTENCE_END.finditer(text))


def text_windows(text: str, limit: int) -> Iterator[tuple[int, int, str]]:
    """Pack complete sentences. Overlap hard cuts of a long sentence for recall."""
    if limit <= 0:
        raise ValueError("Text window size must be positive")
    overlap = min(48, limit // 5)
    start = cursor = 0
    for end in chain(sentence_ends(text), [len(text)]):
        if end - start > limit and cursor > start:
            yield start, cursor, text[start:cursor]
            start = cursor
        while end - start > limit:
            yield start, start + limit, text[start:start + limit]
            start += limit - overlap
        cursor = end

    if start < len(text):
        yield start, len(text), text[start:]


def document_excerpt(text: str, limit: int) -> str:
    """Bound scene classification input. Risk recall still scans the whole source."""
    if len(text) <= limit:
        return text
    separator = "\n[…]\n"
    if limit < 36:
        return text[:limit]
    width = (limit - 2 * len(separator)) // 3
    center = (len(text) - width) // 2
    return separator.join((text[:width], text[center:center + width], text[-width:]))


def sentence_spans(text: str) -> Iterator[tuple[int, int]]:
    """Return non-empty sentence ranges, preserving source whitespace and punctuation."""
    start = 0
    for end in sentence_ends(text):
        yield start, end
        start = end
    if start < len(text):
        yield start, len(text)
