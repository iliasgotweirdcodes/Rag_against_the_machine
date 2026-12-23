"""Persistent SQLite FTS5 BM25 index with code-aware lexical tokens."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from tqdm import tqdm

from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.python_chunker import chunk_python
from src.models import MinimalSource


_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*|[0-9]+")
_CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")
_SYMBOL = re.compile(r"==|!=|<=|>=|->|::|[./@#*+=<>]")
_SYMBOL_NAMES = {
    "==": "sym_equal", "!=": "sym_not_equal", "<=": "sym_lte",
    ">=": "sym_gte", "->": "sym_arrow", "::": "sym_scope",
    ".": "sym_dot", "/": "sym_slash", "@": "sym_at",
    "#": "sym_hash", "*": "sym_star", "+": "sym_plus",
    "=": "sym_assign", "<": "sym_less", ">": "sym_greater",
}
_SUFFIXES = {
    ".py", ".pyi", ".md", ".mdx", ".rst", ".txt", ".yaml",
    ".yml", ".toml", ".json", ".sh", ".jinja", ".j2", ".cpp",
    ".cc", ".h", ".hpp", ".c", ".cu", ".css", ".js", ".ts",
}
_STOP = {
    "a", "an", "and", "are", "as", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or",
    "the", "this", "to", "what", "when", "where", "which", "with",
}


def tokenize(value: str) -> list[str]:
    """Keep identifiers, paths, operators, and split names."""
    result: list[str] = []
    for match in _WORD.finditer(value):
        word = match.group().lower()
        result.append(word)
        pieces = _CAMEL.findall(match.group().replace("_", " "))
        result.extend(
            piece.lower() for piece in pieces if piece.lower() != word
        )
    result.extend(_SYMBOL_NAMES[match.group()]
                  for match in _SYMBOL.finditer(value))
    return result


def _files(corpus_path: Path) -> list[Path]:
    """Select useful textual sources in a deterministic order."""
    return sorted(
        path for path in corpus_path.rglob("*")
        if path.is_file() and path.suffix.lower() in _SUFFIXES
        and not any(part in {".git", "node_modules", "__pycache__"}
                    for part in path.parts)
    )


def build_index(
    corpus_path: Path, index_path: Path, max_chunk_size: int
) -> None:
    """Chunk, tokenize, and atomically replace the FTS5 database."""
    if not 0 < max_chunk_size <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")
    files = _files(corpus_path)
    if not files:
        raise ValueError(f"No readable source files in {corpus_path}")
    index_path.mkdir(parents=True, exist_ok=True)
    database = index_path / "bm25.sqlite3"
    temporary = index_path / "bm25.building.sqlite3"
    temporary.unlink(missing_ok=True)
    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute(
            "CREATE TABLE chunks (id INTEGER PRIMARY KEY, path TEXT NOT NULL, "
            "start INTEGER NOT NULL, end INTEGER NOT NULL)"
        )
        connection.execute(
            "CREATE VIRTUAL TABLE documents USING fts5(body, filepath)"
        )
        count = 0
        with tqdm(files, desc="Chunking", unit="file") as progress, tqdm(
            desc="Tokenizing/ingesting", unit="chunk"
        ) as ingestion:
            for path in progress:
                try:
                    with path.open(
                        "r", encoding="utf-8", newline=""
                    ) as source:
                        content = source.read()
                except (OSError, UnicodeError):
                    continue
                chunks = (chunk_python(content, max_chunk_size)
                          if path.suffix.lower() in {".py", ".pyi"}
                          else chunk_markdown(content, max_chunk_size))
                if path.is_absolute():
                    try:
                        relative = path.relative_to(Path.cwd()).as_posix()
                    except ValueError:
                        relative = path.as_posix()
                else:
                    relative = path.as_posix()
                path_tokens = " ".join(tokenize(relative))
                for chunk, start, end in chunks:
                    count += 1
                    connection.execute(
                        "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                        (count, relative, start, end),
                    )
                    connection.execute(
                        "INSERT INTO documents(rowid, body, filepath) "
                        "VALUES (?, ?, ?)",
                        (count, " ".join(tokenize(chunk)), path_tokens),
                    )
                    ingestion.update()
                if count % 2000 < len(chunks):
                    connection.commit()
        connection.commit()
        connection.close()
        temporary.replace(database)
        print(f"Ingestion complete: {count} chunks saved under {index_path}/")
    except (OSError, sqlite3.Error):
        connection.close()
        temporary.unlink(missing_ok=True)
        raise


def load_index(index_path: Path) -> sqlite3.Connection:
    """Open a completed BM25 database with a clear missing-index error."""
    database = index_path / "bm25.sqlite3"
    if not database.is_file():
        raise ValueError(f"Index not found: {database}; run index first")
    return sqlite3.connect(f"file:{database}?mode=ro", uri=True)


def search(query: str, k: int, index_path: Path) -> list[MinimalSource]:
    """Return the highest-ranked exact source spans for a query."""
    if k <= 0:
        return []
    terms = list(dict.fromkeys(
        term for term in tokenize(query) if term not in _STOP
    ))[:40]
    if not terms:
        return []
    expression = " OR ".join(f'"{term}"' for term in terms)
    try:
        with closing(load_index(index_path)) as connection:
            rows = connection.execute(
                "SELECT chunks.path, chunks.start, chunks.end "
                "FROM documents JOIN chunks ON chunks.id = documents.rowid "
                "WHERE documents MATCH ? "
                "ORDER BY bm25(documents, 1.0, 3.0) LIMIT ?",
                (expression, k),
            ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(f"Cannot search index: {exc}") from exc
    return [
        MinimalSource(
            file_path=path,
            first_character_index=start,
            last_character_index=end,
        )
        for path, start, end in rows
    ]
