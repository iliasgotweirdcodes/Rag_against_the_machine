"""Stub for index construction, loading, and BM25 search."""

from pathlib import Path

from src.models import MinimalSource


def build_index(
    corpus_path: Path, index_path: Path, max_chunk_size: int
) -> None:
    """Build and save a search index for the corpus."""
    raise NotImplementedError("Index building is not implemented yet")


def load_index(index_path: Path) -> None:
    """Load an existing search index."""
    raise NotImplementedError("Index loading is not implemented yet")


def search(query: str, k: int, index_path: Path) -> list[MinimalSource]:
    """Return the top matching sources for a query."""
    raise NotImplementedError("BM25 search is not implemented yet")
