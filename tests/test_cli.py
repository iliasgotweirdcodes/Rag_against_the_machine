"""Tests for CLI validation and batch output paths."""

import json
import subprocess
import sys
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
def test_search_handles_empty_query(
    query: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an empty or whitespace query without a traceback."""
    Cli().search(query)
    assert "Error: query must not be empty" in capsys.readouterr().out


def test_search_handles_zero_k(
    capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject a zero cutoff before searching."""
    Cli().search("example", k=0)
    assert "Error: k must be an integer between" in capsys.readouterr().out


def test_cli_error_has_nonzero_exit_without_traceback() -> None:
    """A shell caller can detect a reported validation failure."""
    result = subprocess.run(
        [sys.executable, "-m", "src", "search", ""],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "Error: query must not be empty" in result.stdout
    assert "Traceback" not in result.stderr


def test_answer_handles_empty_query(
    capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject an empty question before loading the model."""
    Cli().answer("  ")
    assert "Error: query must not be empty" in capsys.readouterr().out


def test_index_reports_missing_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an absent input corpus without a traceback."""
    Cli().index(input_dir=str(tmp_path / "missing"))
    assert "Error: Corpus directory not found" in capsys.readouterr().out


def test_index_reports_empty_corpus(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report an empty corpus cleanly."""
    Cli().index(input_dir=str(tmp_path), index_dir=str(tmp_path / "index"))
    assert "No source files found" in capsys.readouterr().out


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
    assert "Error: k must be an integer between" in capsys.readouterr().out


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
        query: str, k: int, index_path: Path, scope: str | None = None
    ) -> list[MinimalSource]:
        """Return no sources for this CLI output test."""
        return []

    monkeypatch.setattr(bm25, "search", fake_search)
    monkeypatch.setattr(bm25, "load_index", lambda path: {})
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
        question: str, sources: list[MinimalSource], model_name: str,
        context_token_budget: int, max_new_tokens: int,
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


def test_answer_dataset_handles_no_sources(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Save a grounded fallback for questions without sources."""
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
    assert "Saved student_search_results_and_answer" in capsys.readouterr().out


def test_evaluate_reports_missing_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Report a missing results file before evaluating."""
    Cli().evaluate(student_search_results_path=str(tmp_path / "missing.json"))
    assert "Error: File not found" in capsys.readouterr().out


@pytest.mark.parametrize("k", [-1, 0, 1000000])
def test_query_commands_reject_invalid_k(
    k: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject invalid cutoffs without reading the index or loading weights."""
    Cli().search("question", k=k)
    Cli().answer("question", k=k)
    output = capsys.readouterr().out
    assert output.count("Error: k must be an integer between") == 2
    assert "Traceback" not in output


def test_search_and_answer_report_missing_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Tell the user to build an index before query commands."""
    missing = str(tmp_path / "missing")
    Cli().search("question", index_dir=missing)
    Cli().answer("question", index_dir=missing)
    output = capsys.readouterr().out
    assert output.count("run 'index' first") == 2
    assert "Traceback" not in output


def test_search_dataset_reports_missing_index(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Require an index even for a valid empty dataset."""
    dataset = tmp_path / "questions.json"
    save_json(dataset, RagDataset(rag_questions=[]))
    Cli().search_dataset(
        dataset_path=str(dataset), index_dir=str(tmp_path / "missing"),
        save_directory=str(tmp_path / "output"),
    )
    assert "run 'index' first" in capsys.readouterr().out


def test_nonsense_query_reports_no_matches(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Give a short error when no indexed term matches a query."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sample.py").write_text("def widget(): pass\n", encoding="utf-8")
    index = tmp_path / "index"
    bm25.build_index(corpus, index, 100)
    Cli().search("zzzxqvzz", index_dir=str(index))
    Cli().answer("zzzxqvzz", index_dir=str(index))
    output = capsys.readouterr().out
    assert output.count("Error: No matching sources found") == 2
    assert "Traceback" not in output


def test_answer_reports_model_load_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Print a model failure once without exposing a traceback."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "sample.py").write_text("def widget(): pass\n", encoding="utf-8")
    index = tmp_path / "index"
    bm25.build_index(corpus, index, 100)

    def fail_load(name: str) -> None:
        """Simulate a failed download without contacting the network."""
        raise ValueError(f"Cannot load generation model {name}")

    monkeypatch.setattr(answerer, "_load_model", fail_load)
    Cli().answer("widget", index_dir=str(index), model_name="missing/model")
    output = capsys.readouterr().out
    assert "Error: Cannot load generation model missing/model" in output
    assert "Traceback" not in output


def test_answer_dataset_preserves_success_after_one_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save an empty answer for a failed question and continue the batch."""
    source = MinimalSource(
        file_path="sample.py", first_character_index=0,
        last_character_index=1,
    )
    path = tmp_path / "results.json"
    save_json(
        path,
        StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id=key, question=key, retrieved_sources=[source]
                )
                for key in ("bad", "good")
            ],
            k=1,
        ),
    )

    def sometimes_fail(
        question: str, sources: list[MinimalSource], model_name: str,
        context_token_budget: int, max_new_tokens: int,
    ) -> str:
        """Fail the first question and answer the second."""
        if question == "bad":
            raise ValueError("simulated model error")
        return "Grounded answer."

    monkeypatch.setattr(answerer, "answer", sometimes_fail)
    output_dir = tmp_path / "answers"
    Cli().answer_dataset(
        student_search_results_path=str(path),
        save_directory=str(output_dir),
    )
    result = load_json(output_dir / "results.json",
                       StudentSearchResultsAndAnswer)
    assert [item.answer for item in result.search_results] == [
        "", "Grounded answer.",
    ]
    assert "Error: simulated model error" in capsys.readouterr().out


def test_answer_dataset_reports_bad_input_and_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Handle missing JSON, malformed JSON, and an unwritable destination."""
    Cli().answer_dataset(
        student_search_results_path=str(tmp_path / "missing.json")
    )
    malformed = tmp_path / "malformed.json"
    malformed.write_text("{", encoding="utf-8")
    Cli().answer_dataset(student_search_results_path=str(malformed))
    valid = tmp_path / "valid.json"
    save_json(valid, StudentSearchResults(search_results=[], k=1))
    blocked = tmp_path / "blocked"
    blocked.write_text("occupied", encoding="utf-8")
    Cli().answer_dataset(
        student_search_results_path=str(valid),
        save_directory=str(blocked),
    )
    output = capsys.readouterr().out
    assert "Error: File not found" in output
    assert "Error: Malformed JSON" in output
    assert "Error: Cannot write to" in output
    assert "Traceback" not in output


def test_answer_dataset_interrupt_saves_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep completed answers on Ctrl+C and resume without repeating them."""
    input_path = tmp_path / "questions.json"
    save_json(input_path, StudentSearchResults(
        search_results=[MinimalSearchResults(
            question_id=str(index), question=f"Question {index}",
            retrieved_sources=[],
        ) for index in range(3)], k=10,
    ))
    calls: list[str] = []

    def interrupt_second(
        question: str, sources: list[MinimalSource], model_name: str,
        context_token_budget: int, max_new_tokens: int,
    ) -> str:
        calls.append(question)
        if question == "Question 1":
            raise KeyboardInterrupt
        return question

    monkeypatch.setattr(answerer, "answer", interrupt_second)
    output_dir = tmp_path / "answers"
    Cli().answer_dataset(str(input_path), str(output_dir))
    checkpoint = output_dir / "questions.partial.json"
    assert checkpoint.exists()
    assert not (output_dir / "questions.json").exists()
    partial = load_json(checkpoint, StudentSearchResultsAndAnswer)
    assert [item.question_id for item in partial.search_results] == ["0"]

    def finish(
        question: str, sources: list[MinimalSource], model_name: str,
        context_token_budget: int, max_new_tokens: int,
    ) -> str:
        calls.append(question)
        return question

    monkeypatch.setattr(answerer, "answer", finish)
    Cli().answer_dataset(str(input_path), str(output_dir))
    final = load_json(output_dir / "questions.json",
                      StudentSearchResultsAndAnswer)
    assert [item.question_id for item in final.search_results] == [
        "0", "1", "2",
    ]
    assert calls == ["Question 0", "Question 1", "Question 1", "Question 2"]
    assert not checkpoint.exists()
    assert "Interrupted; saved 1 answers" in capsys.readouterr().out


def test_answer_prints_all_retrieved_sources(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return all k source locations even when the prompt uses top three."""
    sources = [
        MinimalSource(
            file_path=f"source_{index}.py",
            first_character_index=0,
            last_character_index=10,
        )
        for index in range(5)
    ]

    def fake_search(
        query: str, k: int, index_path: Path, scope: str | None = None
    ) -> list[MinimalSource]:
        """Return five ranked locations for the CLI result."""
        return sources[:k]

    def fake_answer(
        question: str, found: list[MinimalSource], model_name: str,
        context_token_budget: int, max_new_tokens: int,
    ) -> str:
        """Accept all retrieved locations before prompt trimming."""
        assert found == sources
        return "Answer."

    monkeypatch.setattr(bm25, "search", fake_search)
    monkeypatch.setattr(answerer, "answer", fake_answer)
    Cli().answer("Question?", k=5)
    output = json.loads(capsys.readouterr().out)
    assert output["answer"] == "Answer."
    assert len(output["retrieved_sources"]) == 5
