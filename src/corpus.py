"""Discover readable corpus files while preserving dataset source paths."""

import logging
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


LOGGER = logging.getLogger(__name__)
_SKIP_DIRECTORIES = {".git", "__pycache__", "node_modules", ".venv"}
_BINARY_SUFFIXES = {
    ".apng", ".avif", ".bin", ".bmp", ".class", ".cur",
    ".dll", ".eps", ".gif", ".heic", ".heif", ".ico",
    ".icns", ".jpeg", ".jpg", ".jxl", ".mp3", ".mp4",
    ".onnx", ".pdf", ".png", ".psd", ".pyc",
    ".safetensors", ".so", ".sqlite3", ".svg", ".svgz",
    ".tga", ".tif", ".tiff", ".webp", ".xcf", ".zip",
}
_LOCK_NAMES = {
    "cargo.lock", "gemfile.lock", "package-lock.json", "pipfile.lock",
    "pnpm-lock.yaml", "poetry.lock", "uv.lock", "yarn.lock",
}


@dataclass(frozen=True)
class CorpusFile:
    """A source path relative to the project root and its original text."""

    file_path: str
    text: str


@dataclass(frozen=True)
class SkippedEntry:
    """A file or pruned directory and the reason it was ignored."""

    path: str
    reason: str


@dataclass
class CorpusWalker:
    """Yield text files under root and retain a discovery audit."""

    root: Path = Path("data/raw")
    project_root: Path = Path(".")
    max_file_size_bytes: int = 2_000_000
    skipped: list[SkippedEntry] = field(default_factory=list, init=False)
    extension_counts: Counter[str] = field(default_factory=Counter, init=False)

    def __post_init__(self) -> None:
        if self.max_file_size_bytes <= 0:
            raise ValueError("max_file_size_bytes must be positive")

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.project_root).as_posix()

    def _skip(self, path: Path, reason: str) -> None:
        self.skipped.append(SkippedEntry(self._relative(path), reason))

    def walk(self) -> Iterator[CorpusFile]:
        """Walk stably and log indexed extension counts when exhausted."""
        self.skipped.clear()
        self.extension_counts.clear()
        project_root = self.project_root.resolve()
        root = self.root.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {self.root}")
        if not root.is_relative_to(project_root):
            raise ValueError("Corpus root must be inside project_root")

        # Work with absolute paths internally; _relative keeps data/raw/.
        self.project_root = project_root
        for directory, dirs, files in os.walk(root, followlinks=False):
            parent = Path(directory)
            kept_dirs = []
            for name in sorted(dirs):
                path = parent / name
                if name in _SKIP_DIRECTORIES:
                    self._skip(path, "excluded directory")
                elif path.is_symlink():
                    self._skip(path, "symbolic link")
                else:
                    kept_dirs.append(name)
            dirs[:] = kept_dirs

            for name in sorted(files):
                path = parent / name
                suffix = path.suffix.lower()
                if path.is_symlink():
                    self._skip(path, "symbolic link")
                    continue
                if name.lower() in _LOCK_NAMES or suffix == ".lock":
                    self._skip(path, "lock file")
                    continue
                if name == ".gitkeep":
                    self._skip(path, "placeholder")
                    continue
                if suffix in _BINARY_SUFFIXES:
                    self._skip(path, "binary extension")
                    continue
                try:
                    if path.stat().st_size > self.max_file_size_bytes:
                        self._skip(path, "over size limit")
                        continue
                    contents = path.read_bytes()
                except OSError as exc:
                    self._skip(path, f"read error: {exc}")
                    continue
                if len(contents) > self.max_file_size_bytes:
                    self._skip(path, "over size limit")
                    continue
                sample = contents[:8192]
                controls = sum(byte < 32 and byte not in (9, 10, 12, 13)
                               for byte in sample)
                binary_controls = sample and controls / len(sample) > 0.01
                if b"\0" in sample or binary_controls:
                    self._skip(path, "binary content")
                    continue
                text = contents.decode("utf-8", errors="replace")
                self.extension_counts[suffix or "[none]"] += 1
                yield CorpusFile(self._relative(path), text)

        LOGGER.info("Corpus files: %d; skipped: %d",
                    sum(self.extension_counts.values()), len(self.skipped))
        for extension, count in sorted(self.extension_counts.items()):
            LOGGER.info("Corpus extension %s: %d", extension, count)

    def __iter__(self) -> Iterator[CorpusFile]:
        return self.walk()
