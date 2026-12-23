"""Tests for CLI validation and batch output paths."""

from pathlib import Path

import pytest

from src.cli import Cli
from src.io_utils import load_json, save_json
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from src.retrieval import bm25
from src.generation import answerer


@pytest.mark.parametrize("query", ["", "   \t"])
def test_search_rejects_empty_query(
    query: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Print a clear error for empty or whitespace queries."""
    Cli().search(query)
    assert "Error: Query must contain" in capsys.readouterr().out


def test_search_rejects_nonpositive_k(
    capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject k before invoking the unfinished retriever."""
    Cli().search("example", k=0)
    assert "Error: k must be a positive integer" in capsys.readouterr().out


def test_answer_rejects_empty_query(
    capsys: pytest.CaptureFixture[str]
) -> None:
    """Validate a single answer query before searching."""
    Cli().answer("  ")
    assert "Error: Query must contain" in capsys.readouterr().out


def test_index_reports_missing_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an absent input corpus without a traceback."""
    Cli().index(input_dir=str(tmp_path / "missing"))
    assert "Error: Corpus directory not found" in capsys.readouterr().out


def test_index_reports_empty_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an empty corpus as a normal CLI error."""
    Cli().index(input_dir=str(tmp_path), index_dir=str(tmp_path / "index"))
    assert "No readable source files" in capsys.readouterr().out


def test_search_dataset_reports_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report missing dataset files before invoking search."""
    Cli().search_dataset(dataset_path=str(tmp_path / "missing.json"))
    assert "Error: File not found" in capsys.readouterr().out


def test_search_dataset_rejects_nonpositive_k(
    capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject an invalid cutoff before reading a dataset file."""
    Cli().search_dataset(k=-1)
    assert "Error: k must be a positive integer" in capsys.readouterr().out


def test_search_dataset_reports_malformed_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report invalid JSON syntax without a traceback."""
    path = tmp_path / "broken.json"
    with path.open("w", encoding="utf-8") as file:
        file.write("{")
    Cli().search_dataset(dataset_path=str(path))
    assert "Error: Malformed JSON" in capsys.readouterr().out


def test_search_dataset_reports_wrong_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report a JSON object missing required dataset fields."""
    path = tmp_path / "wrong.json"
    with path.open("w", encoding="utf-8") as file:
        file.write("{}")
    Cli().search_dataset(dataset_path=str(path))
    assert "Error: Invalid JSON shape" in capsys.readouterr().out


def test_search_dataset_reports_unwritable_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an output path that is a file."""
    dataset = tmp_path / "questions.json"
    save_json(dataset, RagDataset(rag_questions=[]))
    output = tmp_path / "occupied"
    with output.open("w", encoding="utf-8") as file:
        file.write("occupied")
    Cli().search_dataset(
        dataset_path=str(dataset), save_directory=str(output)
    )
    assert "Error: Cannot write to" in capsys.readouterr().out


def test_search_dataset_creates_output_and_uses_input_name(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save searched questions under the dataset's filename."""
    dataset = tmp_path / "questions.json"
    save_json(
        dataset,
        RagDataset(
            rag_questions=[
                UnansweredQuestion(question_id="q1", question="Hi?")
            ]
        ),
    )

    def fake_search(
        query: str, k: int, index_path: Path
    ) -> list[MinimalSource]:
        """Return no sources for this CLI output test."""
        return []

    monkeypatch.setattr(bm25, "search", fake_search)
    output_dir = tmp_path / "new" / "results"
    Cli().search_dataset(
        dataset_path=str(dataset), save_directory=str(output_dir)
    )
    output = output_dir / "questions.json"
    assert output.is_file()
    saved = load_json(output, StudentSearchResults)
    assert saved.search_results[0].question_id == "q1"
    assert (
        f"Saved student_search_results to {output}"
        in capsys.readouterr().out
    )


def test_answer_dataset_creates_output_and_uses_input_name(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save generated answers under the search-results filename."""
    input_path = tmp_path / "questions.json"
    save_json(
        input_path,
        StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id="q1", question="Hi?", retrieved_sources=[]
                )
            ],
            k=10,
        ),
    )

    def fake_answer(
        question: str, sources: list[MinimalSource], model_name: str
    ) -> str:
        """Return a fixed answer for this CLI output test."""
        return "Hello."

    monkeypatch.setattr(answerer, "answer", fake_answer)
    output_dir = tmp_path / "new" / "answers"
    Cli().answer_dataset(
        student_search_results_path=str(input_path),
        save_directory=str(output_dir),
    )
    output = output_dir / "questions.json"
    assert load_json(
        output, StudentSearchResultsAndAnswer
    ).search_results[0].answer == "Hello."
    assert (
        f"Saved student_search_results_and_answer to {output}"
        in capsys.readouterr().out
    )


def test_answer_dataset_reports_wrong_shape(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report invalid saved search results before generating answers."""
    path = tmp_path / "wrong.json"
    with path.open("w", encoding="utf-8") as file:
        file.write("[]")
    Cli().answer_dataset(student_search_results_path=str(path))
    assert "Error: Invalid JSON shape" in capsys.readouterr().out


def test_answer_dataset_with_no_sources(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Save a grounded fallback when no context is available."""
    path = tmp_path / "results.json"
    save_json(
        path,
        StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id="q1", question="Hi?", retrieved_sources=[]
                )
            ],
            k=1,
        ),
    )
    Cli().answer_dataset(
        student_search_results_path=str(path),
        save_directory=str(tmp_path / "answers"),
    )
    output = load_json(tmp_path / "answers" / "results.json",
                       StudentSearchResultsAndAnswer)
    assert "could not find relevant source context" in (
        output.search_results[0].answer
    )


def test_evaluate_reports_missing_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report a missing results file before evaluating."""
    Cli().evaluate(student_search_results_path=str(tmp_path / "missing.json"))
    assert "Error: File not found" in capsys.readouterr().out
