"""Split Python at definitions while preserving exact character offsets."""

import re

from src.chunking.common import split_spans


_DEFINITION = re.compile(r"^(?:async\s+def|def|class|@)\b|^@")


def chunk_python(text: str, max_chunk_size: int) -> list[tuple[str, int, int]]:
    """Return text and character ranges for Python chunks."""
    return split_spans(text, max_chunk_size, _DEFINITION, 500)
