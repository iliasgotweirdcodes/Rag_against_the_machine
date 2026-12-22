"""Stub for grounded answer generation."""

from src.models import MinimalSource


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def answer(
    question: str,
    sources: list[MinimalSource],
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Generate an answer from retrieved sources."""
    raise NotImplementedError("Answer generation is not implemented yet")
