"""Offset-preserving chunk assembly shared by source formats."""

import re


def split_spans(
    text: str, limit: int, boundary: re.Pattern[str], minimum: int
) -> list[tuple[str, int, int]]:
    """Group lines at boundaries without changing source text."""
    if limit <= 0:
        raise ValueError("max_chunk_size must be positive")
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    starts: list[int] = []
    offset = 0
    for line in lines:
        starts.append(offset)
        offset += len(line)
    spans: list[tuple[str, int, int]] = []
    start = 0
    for line, position in zip(lines, starts):
        if position > start and (
            position - start + len(line) > limit
            or (position - start >= minimum and boundary.match(line))
        ):
            spans.append((text[start:position], start, position))
            start = position
        while position + len(line) - start > limit:
            end = start + limit
            if end <= position:
                end = min(position + len(line), start + limit)
            spans.append((text[start:end], start, end))
            start = end
    if start < len(text):
        spans.append((text[start:], start, len(text)))
    return spans
