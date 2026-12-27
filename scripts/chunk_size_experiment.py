"""Measure retrieval recall and index cost at four chunk sizes."""

import argparse
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import evaluation  # noqa: E402
from src.io_utils import load_json  # noqa: E402
from src.models import (  # noqa: E402
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
)
from src.retrieval import bm25  # noqa: E402

CHUNK_SIZES = (500, 1000, 1500, 2000)


@dataclass
class Result:
    """Hold one dataset's retrieval and index measurements."""

    size: int
    dataset: str
    questions: int
    chunks: int
    index_mib: float
    index_seconds: float
    search_seconds: float
    scores: dict[int, float]


def _parser() -> argparse.ArgumentParser:
    """Accept corpus, datasets, index destination, and report path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path,
                        default=Path("data/raw"))
    parser.add_argument("--docs-dataset", type=Path,
                        default=Path("data/datasets/AnsweredQuestions/"
                                     "dataset_docs_public.json"))
    parser.add_argument("--code-dataset", type=Path,
                        default=Path("data/datasets/AnsweredQuestions/"
                                     "dataset_code_public.json"))
    parser.add_argument("--default-index-dir", type=Path,
                        default=Path("data/processed"))
    parser.add_argument("--report-path", type=Path,
                        default=Path("data/output/reports/"
                                     "chunk_size_experiment.md"))
    parser.add_argument("--k1", type=float, default=1.2)
    parser.add_argument("--b", type=float, default=0.75)
    return parser


def _search_dataset(
    dataset: RagDataset, index_dir: Path, scope: str,
    k1: float, b: float,
) -> tuple[dict[int, float], float]:
    """Search all questions at k=10 and score against their gold spans."""
    start = time.perf_counter()
    rows = [
        MinimalSearchResults(
            question_id=item.question_id,
            question=item.question,
            retrieved_sources=bm25.search(
                item.question, 10, index_dir, scope, k1, b
            ),
        )
        for item in dataset.rag_questions
    ]
    search_seconds = time.perf_counter() - start
    scores = evaluation.recall_scores(
        dataset, StudentSearchResults(search_results=rows, k=10)
    )
    return scores, search_seconds


def _render(
    results: list[Result], restored_seconds: float | None,
    k1: float, b: float,
) -> str:
    """Render measured costs and recall into one Markdown table."""
    lines = [
        "# Chunk-size experiment",
        "",
        f"Public answered datasets; BM25 k1={k1}, b={b}; k=10; source-span "
        "IoU threshold 0.05. Each size was built in a separate temporary "
        "directory. Times are wall-clock seconds.",
        "",
        "| Chunk size | Dataset | Questions | Chunks | Index MiB | "
        "Index s | Search s | Recall@1 | @3 | @5 | @10 |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |",
    ]
    for result in results:
        lines.append(
            f"| {result.size} | {result.dataset} | {result.questions} | "
            f"{result.chunks} | {result.index_mib:.2f} | "
            f"{result.index_seconds:.2f} | {result.search_seconds:.2f} | "
            f"{result.scores[1]:.3f} | {result.scores[3]:.3f} | "
            f"{result.scores[5]:.3f} | {result.scores[10]:.3f} |"
        )
    if restored_seconds is not None:
        lines.extend([
            "",
            "The default 2000-character index was rebuilt under the "
            f"requested index directory in {restored_seconds:.2f} seconds.",
        ])
    return "\n".join(lines) + "\n"


def _save(path: Path, results: list[Result],
          restored_seconds: float | None,
          k1: float, b: float) -> None:
    """Persist the current experiment results as Markdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write(_render(results, restored_seconds, k1, b))


def main() -> int:
    """Build four temporary indices, score them, then restore the default."""
    args = _parser().parse_args()
    results: list[Result] = []
    restored_seconds: float | None = None
    try:
        docs = load_json(args.docs_dataset, RagDataset)
        code = load_json(args.code_dataset, RagDataset)
        with tempfile.TemporaryDirectory(prefix="rag-chunks-") as temporary:
            for size in CHUNK_SIZES:
                index_dir = Path(temporary) / str(size)
                start = time.perf_counter()
                bm25.build_index(args.corpus_dir, index_dir, size)
                index_seconds = time.perf_counter() - start
                index = bm25.load_index(index_dir)
                chunks = len(index["sources"])
                index_mib = (
                    (index_dir / bm25.INDEX_FILE).stat().st_size / 1024 ** 2
                )
                for label, dataset in (("docs", docs), ("code", code)):
                    scores, search_seconds = _search_dataset(
                        dataset, index_dir, label, args.k1, args.b
                    )
                    results.append(Result(
                        size=size, dataset=label,
                        questions=len(dataset.rag_questions),
                        chunks=chunks, index_mib=index_mib,
                        index_seconds=index_seconds,
                        search_seconds=search_seconds,
                        scores=scores,
                    ))
                    _save(
                        args.report_path, results, None, args.k1, args.b
                    )
                    print(
                        f"{size} {label}: recall@5={scores[5]:.3f}; "
                        f"index={index_seconds:.2f}s",
                        flush=True,
                    )
        start = time.perf_counter()
        bm25.build_index(args.corpus_dir, args.default_index_dir, 2000)
        restored_seconds = time.perf_counter() - start
        _save(
            args.report_path, results, restored_seconds, args.k1, args.b
        )
        print(
            _render(results, restored_seconds, args.k1, args.b),
            flush=True,
        )
        return 0
    except Exception as exc:
        detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"Error: {detail}", flush=True)
        if results:
            _save(
                args.report_path, results, restored_seconds,
                args.k1, args.b,
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
