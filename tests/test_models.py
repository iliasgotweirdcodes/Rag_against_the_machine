"""Tests for the subject's Pydantic data models."""

from uuid import UUID

import pytest
from pydantic import ValidationError

from src.models import (
    AnsweredQuestion,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)


def test_valid_source_range() -> None:
    """Accept a source with ordered character indexes."""
    source = MinimalSource(
        file_path="vllm/example.py",
        first_character_index=0,
        last_character_index=10,
    )
    assert source.last_character_index == 10


@pytest.mark.parametrize("first,last", [(-1, 10), (0, -1), (10, 9)])
def test_invalid_source_range(first: int, last: int) -> None:
    """Reject negative and reversed character indexes."""
    with pytest.raises(ValidationError):
        MinimalSource(
            file_path="vllm/example.py",
            first_character_index=first,
            last_character_index=last,
        )


def test_question_id_defaults_to_uuid() -> None:
    """Generate a unique UUID string for each new question."""
    first = UnansweredQuestion(question="One?")
    second = UnansweredQuestion(question="Two?")
    assert str(UUID(first.question_id)) == first.question_id
    assert first.question_id != second.question_id


def test_subject_model_composition() -> None:
    """Build dataset and result envelopes with the expected fields."""
    source = MinimalSource(
        file_path="a.py", first_character_index=0, last_character_index=10
    )
    question = AnsweredQuestion(
        question_id="q1", question="Example?", sources=[source], answer="Yes."
    )
    dataset = RagDataset(rag_questions=[question])
    result = MinimalSearchResults(
        question_id="q1", question="Example?", retrieved_sources=[source]
    )
    answer = MinimalAnswer(
        question_id="q1",
        question="Example?",
        retrieved_sources=[source],
        answer="Yes.",
    )
    search_batch = StudentSearchResults(search_results=[result], k=1)
    answer_batch = StudentSearchResultsAndAnswer(
        search_results=[answer], k=1
    )
    assert dataset.rag_questions[0].question_id == "q1"
    assert search_batch.search_results[0].retrieved_sources == [source]
    assert answer_batch.search_results[0].answer == "Yes."
