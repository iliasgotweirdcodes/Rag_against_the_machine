"""Persistent lexical BM25 index with code-aware tokenization."""

import math
import pickle
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.python_chunker import chunk_python
from src.models import MinimalSource

INDEX_FILE = "bm25.pkl"
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
TEXT_SUFFIXES = {".py", ".md", ".rst", ".txt", ".toml", ".yaml",
                 ".yml", ".json", ".sh", ".cmake", ".cpp", ".h",
                 ".hpp", ".cu", ".cuh", ".jinja", ".js"}
STOP = {"a", "an", "and", "are", "as", "at", "be", "by", "can",
        "do", "does", "for", "from", "how", "in", "is", "it", "of",
        "on", "or", "the", "to", "used", "using", "vllm", "what",
        "when", "where", "which", "with", "why", "its", "s"}
WORD = re.compile(r"[A-Za-z][A-Za-z_0-9]*|\d+")
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """Preserve identifiers and split their snake/camel components."""
    tokens: list[str] = []
    for match in WORD.finditer(text):
        word = match.group()
        low = word.lower()
        if low not in STOP and len(low) > 1:
            tokens.append(low)
        for part in word.split("_"):
            for piece in CAMEL.split(part):
                piece = piece.lower()
                if piece != low and piece not in STOP and len(piece) > 1:
                    tokens.append(piece)
    return tokens


def _corpus_files(corpus_path: Path) -> list[Path]:
    """Find readable source-like files beneath the requested corpus."""
    return sorted(p for p in corpus_path.rglob("*")
                  if p.is_file() and (p.suffix.lower() in TEXT_SUFFIXES
                                      or p.name == "CMakeLists.txt"))


def build_index(
    corpus_path: Path, index_path: Path, max_chunk_size: int
) -> None:
    """Chunk the corpus, tokenize it, and persist BM25 posting lists."""
    if not 0 < max_chunk_size <= 2000:
        raise ValueError("max_chunk_size must be between 1 and 2000")
    files = _corpus_files(corpus_path)
    if not files:
        raise ValueError(f"No source files found under {corpus_path}")
    chunks: list[tuple[str, int, int, str]] = []
    root = Path.cwd().resolve()
    for path in tqdm(files, desc="Chunking", unit="file"):
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if "\x00" in content:
            continue
        try:
            relative = path.resolve().relative_to(root).as_posix()
        except ValueError:
            relative = path.as_posix()
        chunker = (chunk_python if path.suffix.lower() == ".py"
                   else chunk_markdown)
        for body, start, end in chunker(content, max_chunk_size):
            if body.strip():
                chunks.append((relative, start, end, body))
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    sources: list[tuple[str, int, int]] = []
    lengths: list[int] = []
    for path, start, end, body in tqdm(
        chunks, desc="Tokenizing/ingesting", unit="chunk"
    ):
        terms = tokenize(body)
        name_terms = tokenize(Path(path).stem)
        terms.extend(name_terms * 3)
        terms.extend(tokenize(Path(path).parent.name))
        counts = Counter(terms)
        doc_id = len(sources)
        sources.append((path, start, end))
        lengths.append(sum(counts.values()))
        for term, frequency in counts.items():
            postings[term].append((doc_id, frequency))
    index: dict[str, Any] = {
        "sources": sources, "lengths": lengths,
        "postings": dict(postings), "max_chunk_size": max_chunk_size,
    }
    try:
        index_path.mkdir(parents=True, exist_ok=True)
        with (index_path / INDEX_FILE).open("wb") as file:
            pickle.dump(index, file, protocol=pickle.HIGHEST_PROTOCOL)
    except OSError as exc:
        raise ValueError(
            f"Cannot save index under {index_path}: {exc}"
        ) from exc
    load_index.cache_clear()
    print(
        f"Ingestion complete! Indexed {len(files)} files "
        f"and {len(sources)} chunks. Indices saved under {index_path}/"
    )


@lru_cache(maxsize=2)
def load_index(index_path: Path) -> dict[str, Any]:
    """Load the local persistent index once per process."""
    try:
        with (index_path / INDEX_FILE).open("rb") as file:
            data: dict[str, Any] = pickle.load(file)
        return data
    except FileNotFoundError as exc:
        raise ValueError(
            f"Index not found under {index_path}; run 'index' first"
        ) from exc
    except (OSError, pickle.UnpicklingError, EOFError) as exc:
        raise ValueError(
            f"Cannot load index under {index_path}: {exc}"
        ) from exc


def search(
    query: str, k: int, index_path: Path, scope: str | None = None,
    k1: float = DEFAULT_K1, b: float = DEFAULT_B,
) -> list[MinimalSource]:
    """Rank chunks with BM25 and return source locations."""
    if k <= 0 or not query.strip():
        return []
    if k1 <= 0 or not 0 <= b <= 1:
        raise ValueError("BM25 needs k1 > 0 and b between 0 and 1")
    index = load_index(index_path)
    sources = index["sources"]
    lengths = index["lengths"]
    postings = index["postings"]
    n = len(sources)
    if not n:
        return []
    average = sum(lengths) / n
    scores: dict[int, float] = defaultdict(float)
    query_terms = Counter(tokenize(query))
    for term, q_count in query_terms.items():
        hits = postings.get(term)
        if not hits:
            continue
        idf = math.log1p((n - len(hits) + 0.5) / (len(hits) + 0.5))
        for doc_id, tf in hits:
            length_norm = k1 * (1 - b + b * lengths[doc_id] / average)
            score = idf * tf * (k1 + 1) / (tf + length_norm)
            scores[doc_id] += score * min(q_count, 2)
    if scope == "docs":
        for doc_id in scores:
            if "/docs/" in sources[doc_id][0]:
                scores[doc_id] *= 1.18
    elif scope == "code":
        for doc_id in scores:
            if sources[doc_id][0].endswith(".py"):
                scores[doc_id] *= 1.15
    ranked = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [MinimalSource(file_path=sources[i][0],
                          first_character_index=sources[i][1],
                          last_character_index=sources[i][2])
            for i in ranked[:k]]
