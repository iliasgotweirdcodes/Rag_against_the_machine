"""Check source offsets and persisted retrieval on a small corpus."""

from pathlib import Path

from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.python_chunker import chunk_python
from src.retrieval.bm25 import build_index, search


def test_chunk_offsets_are_exact() -> None:
    """Both chunkers must return verbatim bounded Python slices."""
    text = "# Heading\n\nFirst line.\n\n## Other\n" + "word " * 100
    for chunker in (chunk_python, chunk_markdown):
        chunks = chunker(text, 80)
        assert chunks
        for body, start, end in chunks:
            assert body == text[start:end]
            assert 0 < end - start <= 80


def test_index_search_returns_exact_source(tmp_path: Path) -> None:
    """Persist a lexical index and retrieve its matching span."""
    corpus = tmp_path / "raw"
    corpus.mkdir()
    (corpus / "sample.py").write_text(
        "def frobnicate_widget():\n    return 42\n", encoding="utf-8"
    )
    index = tmp_path / "processed"
    build_index(corpus, index, 80)
    results = search("frobnicate_widget", 1, index)
    assert len(results) == 1
    source = results[0]
    assert source.file_path == (corpus / "sample.py").as_posix()
    content = (corpus / "sample.py").read_text(encoding="utf-8")
    assert "frobnicate_widget" in content[
        source.first_character_index:source.last_character_index
    ]
