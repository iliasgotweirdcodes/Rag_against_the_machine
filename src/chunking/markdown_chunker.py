"""Stub for splitting Markdown into indexed chunks."""


def chunk_markdown(
    text: str, max_chunk_size: int
) -> list[tuple[str, int, int]]:
    """Return text and character ranges for Markdown chunks."""
    raise NotImplementedError("Markdown chunking is not implemented yet")
