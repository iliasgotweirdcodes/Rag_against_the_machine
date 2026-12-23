"""Split Python source at line boundaries while retaining exact offsets."""

import re


def chunk_python(text: str, max_chunk_size: int) -> list[tuple[str, int, int]]:
    """Return overlapping code windows with original Python-slice offsets."""
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be positive")
    lines = text.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    chunks: list[tuple[str, int, int]] = []
    start = 0
    while start < len(lines):
        end = start + 1
        while (end < len(offsets) and
               offsets[end] - offsets[start] <= max_chunk_size):
            end += 1
        end -= 1
        if end == start:
            a = offsets[start]
            b = min(a + max_chunk_size, offsets[start + 1])
            while a < offsets[start + 1]:
                b = min(a + max_chunk_size, offsets[start + 1])
                chunks.append((text[a:b], a, b))
                a = b
            start += 1
            continue
        a, b = offsets[start], offsets[end]
        chunks.append((text[a:b], a, b))
        if end == len(lines):
            break
        next_start = end
        target = max(a + 1, b - max_chunk_size // 5)
        for i in range(end - 1, start, -1):
            if offsets[i] <= target and re.match(
                r"\s*(?:async )?(?:def |class |@)", lines[i]
            ):
                next_start = i
                break
        if next_start == end:
            while next_start > start + 1 and offsets[next_start] > target:
                next_start -= 1
        start = max(start + 1, next_start)
    return chunks
