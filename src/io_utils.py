"""Load and save validated JSON files with short error messages."""

import json
import tempfile
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError


ModelT = TypeVar("ModelT", bound=BaseModel)


def load_json(path: str | Path, model_type: type[ModelT]) -> ModelT:
    """Read a JSON file and validate it as the requested model."""
    file_path = Path(path)
    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return model_type.model_validate(data)
    except FileNotFoundError as exc:
        raise ValueError(f"File not found: {file_path}") from exc
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read {file_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {file_path}: {exc.msg}") from exc
    except ValidationError as exc:
        first_error = exc.errors(include_url=False)[0]
        location = ".".join(str(part) for part in first_error["loc"])
        message = first_error["msg"]
        raise ValueError(
            f"Invalid JSON shape in {file_path}: {location}: {message}"
        ) from exc


def save_json(path: str | Path, model: BaseModel) -> None:
    """Create parent directories and write a model as formatted JSON."""
    file_path = Path(path)
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8") as file:
            file.write(model.model_dump_json(indent=2))
            file.write("\n")
    except OSError as exc:
        raise ValueError(f"Cannot write {file_path}: {exc}") from exc


def ensure_writable_directory(path: str | Path) -> Path:
    """Create an output directory and check that it accepts files."""
    directory = Path(path)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory):
            pass
    except OSError as exc:
        raise ValueError(f"Cannot write to {directory}: {exc}") from exc
    return directory
