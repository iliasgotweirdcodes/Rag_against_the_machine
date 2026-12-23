"""Split Markdown and text at headings while preserving exact offsets."""

import re

from src.chunking.common import split_spans


_HEADING = re.compile(r"^(?:#{1,6}\s|[=-]{3,}\s*$|\.\.\s+\w+::)")


def chunk_markdown(
    text: str, max_chunk_size: int
) -> list[tuple[str, int, int]]:
    """Return text and character ranges for Markdown chunks."""
    return split_spans(text, max_chunk_size, _HEADING, 400)
