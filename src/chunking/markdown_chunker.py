"""Split prose at headings and paragraph boundaries with exact offsets."""

import re


def chunk_markdown(
    text: str, max_chunk_size: int
) -> list[tuple[str, int, int]]:
    """Return overlapping prose windows with original Python-slice offsets."""
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")
    boundaries = {0, len(text)}
    for match in re.finditer(r"(?m)^#{1,6} |\n\s*\n", text):
        boundaries.add(match.start())
    points = sorted(boundaries)
    chunks: list[tuple[str, int, int]] = []
    start = 0
    while start < len(text):
        limit = min(len(text), start + max_chunk_size)
        end = max((p for p in points if start < p <= limit), default=limit)
        if end - start < max_chunk_size // 2 and limit < len(text):
            end = limit
        chunks.append((text[start:end], start, end))
        if end == len(text):
            break
        target = max(start + 1, end - max_chunk_size // 5)
        start = max((p for p in points if start < p <= target), default=target)
    return chunks
