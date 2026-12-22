"""Tests for source overlap and recall at k."""

from src.evaluation import recall_scores, source_matches
from src.models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def _source(path: str, first: int, last: int) -> MinimalSource:
    """Build a source range for a test case."""
    return MinimalSource(
        file_path=path,
        first_character_index=first,
        last_character_index=last,
    )


def _dataset(*sources: MinimalSource) -> RagDataset:
    """Build one answered question with the given sources."""
    return RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="Example?",
                sources=list(sources),
                answer="Example.",
            )
        ]
    )


def _results(*sources: MinimalSource) -> StudentSearchResults:
    """Build one search result with the given source order."""
    return StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1",
                question="Example?",
                retrieved_sources=list(sources),
            )
        ],
        k=10,
    )


def test_no_overlap() -> None:
    """Reject disjoint ranges in the same file."""
    assert not source_matches(_source("a.py", 0, 10), _source("a.py", 10, 20))


def test_different_file() -> None:
    """Reject overlapping ranges from different files."""
    assert not source_matches(_source("a.py", 0, 10), _source("b.py", 0, 10))


def test_iou_threshold() -> None:
    """Include a match at the 0.05 IoU threshold."""
    assert source_matches(_source("a.py", 0, 100), _source("a.py", 95, 100))
    assert not source_matches(
        _source("a.py", 0, 100), _source("a.py", 96, 100)
    )


def test_empty_results() -> None:
    """Return zero recall when nothing was retrieved."""
    assert recall_scores(_dataset(_source("a.py", 0, 10)), _results()) == {
        1: 0.0,
        3: 0.0,
        5: 0.0,
        10: 0.0,
    }


def test_recall_cutoffs_and_multiple_sources() -> None:
    """Count each ground-truth source at the appropriate cutoff."""
    dataset = _dataset(_source("a.py", 0, 10), _source("b.py", 0, 10))
    results = _results(
        _source("x.py", 0, 10),
        _source("a.py", 0, 10),
        _source("x.py", 0, 10),
        _source("x.py", 0, 10),
        _source("b.py", 0, 10),
    )
    assert recall_scores(dataset, results) == {
        1: 0.0,
        3: 0.5,
        5: 1.0,
        10: 1.0,
    }


def test_no_ground_truth_sources() -> None:
    """Return zero rather than dividing by zero for an empty dataset."""
    assert recall_scores(_dataset(), _results()) == {
        1: 0.0,
        3: 0.0,
        5: 0.0,
        10: 0.0,
    }


def test_recall_averages_per_question() -> None:
    """Give each question equal weight, regardless of source count."""
    dataset = RagDataset(
        rag_questions=[
            AnsweredQuestion(
                question_id="q1",
                question="First?",
                sources=[_source("a.py", 0, 10)],
                answer="First.",
            ),
            AnsweredQuestion(
                question_id="q2",
                question="Second?",
                sources=[_source("b.py", 0, 10), _source("c.py", 0, 10)],
                answer="Second.",
            ),
        ]
    )
    results = _results(_source("a.py", 0, 10))
    assert recall_scores(dataset, results)[1] == 0.5
