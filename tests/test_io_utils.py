"""Tests for validated JSON file helpers."""

from pathlib import Path

import pytest
from pydantic import BaseModel

from src.io_utils import ensure_writable_directory, load_json, save_json


class SampleModel(BaseModel):
    """Small model used to exercise JSON validation."""

    value: int


def test_json_round_trip(tmp_path: Path) -> None:
    """Create missing directories and read the saved model."""
    path = tmp_path / "new" / "sample.json"
    save_json(path, SampleModel(value=7))
    assert load_json(path, SampleModel) == SampleModel(value=7)


def test_missing_json_file(tmp_path: Path) -> None:
    """Report missing input files with a short message."""
    with pytest.raises(ValueError, match="File not found"):
        load_json(tmp_path / "missing.json", SampleModel)


def test_malformed_json(tmp_path: Path) -> None:
    """Report a JSON syntax error."""
    path = tmp_path / "broken.json"
    with path.open("w", encoding="utf-8") as file:
        file.write("{")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_json(path, SampleModel)


def test_wrong_json_shape(tmp_path: Path) -> None:
    """Report JSON that fails model validation."""
    path = tmp_path / "wrong.json"
    with path.open("w", encoding="utf-8") as file:
        file.write('{"other": 7}')
    with pytest.raises(ValueError, match="Invalid JSON shape"):
        load_json(path, SampleModel)


def test_unwritable_output_path(tmp_path: Path) -> None:
    """Report an output parent that is a regular file."""
    parent = tmp_path / "file"
    with parent.open("w", encoding="utf-8") as file:
        file.write("occupied")
    with pytest.raises(ValueError, match="Cannot write"):
        save_json(parent / "sample.json", SampleModel(value=7))


def test_output_directory_is_created(tmp_path: Path) -> None:
    """Create a missing output directory before processing a batch."""
    directory = tmp_path / "new" / "output"
    assert ensure_writable_directory(directory) == directory
    assert directory.is_dir()


def test_unwritable_output_directory(tmp_path: Path) -> None:
    """Report an output directory path occupied by a file."""
    path = tmp_path / "occupied"
    with path.open("w", encoding="utf-8") as file:
        file.write("file")
    with pytest.raises(ValueError, match="Cannot write"):
        ensure_writable_directory(path)
