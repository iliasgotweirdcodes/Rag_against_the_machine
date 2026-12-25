"""Checks for exclusive-end source span validation."""

import json
from pathlib import Path
from typing import Mapping

from src.chunk_checks import validate_chunks


FIXTURE_ROOT = Path(__file__).parent / "fixtures"


def _fixture_sources() -> list[Mapping[str, object]]:
    dataset = FIXTURE_ROOT / "data/datasets/AnsweredQuestions/tiny.json"
    payload = json.loads(dataset.read_text(encoding="utf-8"))
    questions = payload["rag_questions"]
    return [source for item in questions for source in item["sources"]]


def test_answered_fixture_spans_use_exclusive_end() -> None:
    """Accept all five full-file slices, including end == len(text)."""
    sources = _fixture_sources()
    for source in sources:
        path = FIXTURE_ROOT / str(source["file_path"])
        assert source["last_character_index"] == len(path.read_text())
    report = validate_chunks(sources, project_root=FIXTURE_ROOT)
    assert report.is_valid
    assert report.checked_count == report.valid_count == 5
    assert report.format() == "Checked 5 chunks: 5 valid, 0 invalid."


def test_invalid_ranges_and_missing_files_are_reported(tmp_path: Path) -> None:
    """Give a reason for every invalid chunk without failing the batch."""
    path = tmp_path / "source.txt"
    path.write_bytes(b"A\r\n  \r\n\xc3\xa9")
    long_path = tmp_path / "long.txt"
    long_path.write_text("x" * 2001, encoding="utf-8")
    chunks: list[Mapping[str, object]] = [
        {"file_path": "source.txt", "first_character_index": 0,
         "last_character_index": 1},
        {"file_path": "missing.txt", "first_character_index": 0,
         "last_character_index": 1},
        {"file_path": "source.txt", "first_character_index": -1,
         "last_character_index": 1},
        {"file_path": "source.txt", "first_character_index": 3,
         "last_character_index": 2},
        {"file_path": "source.txt", "first_character_index": 0,
         "last_character_index": 9},
        {"file_path": "source.txt", "first_character_index": 3,
         "last_character_index": 5},
        {"file_path": "source.txt", "first_character_index": 1,
         "last_character_index": 1},
        {"file_path": "long.txt", "first_character_index": 0,
         "last_character_index": 2001},
        {"file_path": "source.txt", "first_character_index": 7,
         "last_character_index": 8},
    ]
    report = validate_chunks(chunks, project_root=tmp_path)
    assert report.checked_count == 9
    assert report.valid_count == 2
    assert not report.is_valid
    reasons = "\n".join(issue.reason for issue in report.issues)
    for phrase in ("does not exist", "0 <= first <= last", "exceeds file "
                   "length", "only whitespace", "exceeds 2000", "empty"):
        assert phrase in reasons
    assert "[7] long.txt" in report.format()


def test_bad_index_types_and_outside_paths(tmp_path: Path) -> None:
    """Reject malformed indexes and paths that escape the project root."""
    report = validate_chunks([
        {"file_path": "x", "first_character_index": True,
         "last_character_index": 1},
        {"file_path": "../outside.txt", "first_character_index": 0,
         "last_character_index": 1},
        {"first_character_index": 0, "last_character_index": 1},
    ], project_root=tmp_path)
    assert report.valid_count == 0
    assert len(report.issues) == 3
