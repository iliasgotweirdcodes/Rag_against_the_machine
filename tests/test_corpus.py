"""Checks for corpus discovery and its skip audit."""

import logging
import shutil
from pathlib import Path

import pytest

from src.corpus import CorpusWalker


FIXTURE_ROOT = Path(__file__).parent / "fixtures"


def test_fixture_files_keep_dataset_paths() -> None:
    """Keep the data/raw prefix and count the five text sources."""
    walker = CorpusWalker(root=FIXTURE_ROOT / "data/raw",
                          project_root=FIXTURE_ROOT)
    files = list(walker)
    assert {item.file_path for item in files} == {
        "data/raw/mini/alpha.py", "data/raw/mini/beta.py",
        "data/raw/mini/docs/start.md", "data/raw/mini/docs/usage.md",
        "data/raw/mini/notes.txt",
    }
    assert walker.extension_counts == {".py": 2, ".md": 2, ".txt": 1}
    assert not walker.skipped
    for item in files:
        assert item.text == (FIXTURE_ROOT / item.file_path).read_text(
            encoding="utf-8")


def test_skips_are_recorded_and_invalid_utf8_is_replaced(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Reject ignored, oversized and binary entries with explicit reasons."""
    shutil.copytree(FIXTURE_ROOT / "data/raw", tmp_path / "data/raw")
    root = tmp_path / "data/raw/mini"
    (root / "asset.png").write_bytes(b"\x89PNG")
    (root / "unknown.dat").write_bytes(b"abc\x00def")
    (root / "package-lock.json").write_text("{}", encoding="utf-8")
    (root / "huge.md").write_text("x" * 101, encoding="utf-8")
    (root / "broken.md").write_bytes(b"caf\xe9\n")
    for directory in (root / ".git", root / "__pycache__"):
        directory.mkdir()
        (directory / "ignored.md").write_text("ignored", encoding="utf-8")

    walker = CorpusWalker(root=tmp_path / "data/raw",
                          project_root=tmp_path,
                          max_file_size_bytes=100)
    with caplog.at_level(logging.INFO, logger="src.corpus"):
        files = list(walker)
    assert len(files) == 6
    assert next(item.text for item in files
                if item.file_path.endswith("broken.md")) == "caf\ufffd\n"
    assert walker.extension_counts == {".py": 2, ".md": 3, ".txt": 1}
    assert {entry.reason for entry in walker.skipped} == {
        "binary extension", "binary content", "lock file",
        "over size limit", "excluded directory",
    }
    assert "Corpus extension .py: 2" in caplog.text
