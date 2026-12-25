"""Validate source spans against their original UTF-8 files."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

from src.models import MinimalSource


@dataclass(frozen=True)
class ChunkIssue:
    """One actionable validation failure for an input chunk."""

    chunk_index: int
    file_path: str
    reason: str


@dataclass
class ChunkCheckReport:
    """Counts and detailed failures from a batch of source spans."""

    checked_count: int = 0
    issues: list[ChunkIssue] = field(default_factory=list)

    @property
    def valid_count(self) -> int:
        return self.checked_count - len({issue.chunk_index
                                         for issue in self.issues})

    @property
    def is_valid(self) -> bool:
        return not self.issues

    def format(self) -> str:
        """Return a concise human-readable report."""
        lines = [f"Checked {self.checked_count} chunks: "
                 f"{self.valid_count} valid, "
                 f"{self.checked_count - self.valid_count} invalid."]
        lines.extend(f"[{issue.chunk_index}] {issue.file_path}: {issue.reason}"
                     for issue in self.issues)
        return "\n".join(lines)


def validate_chunks(
    chunks: Iterable[MinimalSource | Mapping[str, object]],
    project_root: Path = Path("."),
    max_length: int = 2000,
) -> ChunkCheckReport:
    """Check exclusive-end spans using text[first:last], as in the datasets.

    Public dataset spans end at len(text) in several files, and slicing at
    [first:last] yields their source text. The last index is exclusive.
    Newlines are preserved so character offsets agree with the raw files.
    """
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    report = ChunkCheckReport()
    cache: dict[Path, str] = {}
    root = project_root.resolve()
    for index, chunk in enumerate(chunks):
        report.checked_count += 1
        data = (chunk.model_dump() if isinstance(chunk, MinimalSource)
                else chunk)
        path_value = data.get("file_path")
        first = data.get("first_character_index")
        last = data.get("last_character_index")
        label = path_value if isinstance(path_value, str) else "<missing path>"
        if not isinstance(path_value, str) or not path_value:
            report.issues.append(ChunkIssue(index, label, "missing file_path"))
            continue
        if type(first) is not int or type(last) is not int:
            report.issues.append(ChunkIssue(
                index, label, "indexes must be integers"))
            continue
        if first < 0 or last < first:
            report.issues.append(ChunkIssue(index, label,
                                            "require 0 <= first <= last"))
            continue
        if last - first > max_length:
            report.issues.append(ChunkIssue(
                index, label, f"span exceeds {max_length} characters"))
        path = (root / path_value).resolve()
        if not path.is_relative_to(root):
            report.issues.append(ChunkIssue(index, label,
                                            "file is outside project root"))
            continue
        if not path.is_file():
            report.issues.append(ChunkIssue(
                index, label, "file does not exist"))
            continue
        try:
            if path not in cache:
                with path.open("r", encoding="utf-8", errors="replace",
                               newline="") as source:
                    cache[path] = source.read()
        except OSError as exc:
            report.issues.append(ChunkIssue(
                index, label, f"cannot read file: {exc}"))
            continue
        text = cache[path]
        if last > len(text):
            report.issues.append(ChunkIssue(
                index, label,
                f"last index {last} exceeds file length {len(text)}"))
        elif not text[first:last].strip():
            report.issues.append(ChunkIssue(
                index, label, "span is empty or only whitespace"))
    return report
