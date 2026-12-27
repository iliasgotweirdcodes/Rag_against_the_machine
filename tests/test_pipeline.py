"""Integration checks for offset preserving chunking and retrieval."""

from pathlib import Path

from src.chunking.markdown_chunker import chunk_markdown
from src.chunking.python_chunker import chunk_python
from src.retrieval.bm25 import build_index, search, tokenize


def test_chunk_spans_are_exact() -> None:
    """Keep exact, bounded, gap-free spans across both strategies."""
    text = "# Heading\r\nCafé\r\n" + "x" * 2100 + "\r\nclass A:\r\n"
    for chunker in (chunk_markdown, chunk_python):
        chunks = chunker(text, 2000)
        assert all(chunk == text[start:end] for chunk, start, end in chunks)
        assert all(0 < end - start <= 2000 for _, start, end in chunks)
        assert chunks[0][1] == 0
        assert chunks[-1][2] == len(text)
        assert all(left[2] >= right[1] for left, right in
                   zip(chunks, chunks[1:]))


def test_bm25_finds_split_identifier(tmp_path: Path) -> None:
    """Retrieve a code span using words from a snake case identifier."""
    corpus = tmp_path / "data" / "raw" / "example"
    corpus.mkdir(parents=True)
    path = corpus / "worker.py"
    path.write_text("def schedule_pending_requests():\n    pass\n",
                    encoding="utf-8")
    index = tmp_path / "index"
    build_index(corpus, index, 2000)
    results = search("schedule pending requests", 5, index)
    assert results
    source = results[0]
    assert source.file_path == path.as_posix()
    assert source.last_character_index - source.first_character_index <= 2000
    assert "schedule_pending_requests" in path.read_text()[
        source.first_character_index:source.last_character_index
    ]
    assert "schedule_pending_requests" in tokenize(
        "schedule_pending_requests"
    )
