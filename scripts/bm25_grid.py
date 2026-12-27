"""Score a small BM25 parameter grid against both public datasets."""

import argparse
import sys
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

K1_VALUES = (0.9, 1.2, 1.5, 2.0)
B_VALUES = (0.4, 0.75, 0.9)
BASELINE_K1 = 1.2
BASELINE_B = 0.75


@dataclass
class GridResult:
    """Hold one parameter pair's recall and search time."""

    k1: float
    b: float
    docs: dict[int, float]
    code: dict[int, float]
    seconds: float


def _parser() -> argparse.ArgumentParser:
    """Accept index, datasets, and report paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path,
                        default=Path("data/processed"))
    parser.add_argument("--docs-dataset", type=Path,
                        default=Path("data/datasets/AnsweredQuestions/"
                                     "dataset_docs_public.json"))
    parser.add_argument("--code-dataset", type=Path,
                        default=Path("data/datasets/AnsweredQuestions/"
                                     "dataset_code_public.json"))
    parser.add_argument("--report-path", type=Path,
                        default=Path("data/output/reports/bm25_grid.md"))
    return parser


def _score(
    dataset: RagDataset, index_dir: Path, scope: str,
    k1: float, b: float,
) -> dict[int, float]:
    """Search every question and return the four recall cutoffs."""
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
    return evaluation.recall_scores(
        dataset, StudentSearchResults(search_results=rows, k=10)
    )


def _render(results: list[GridResult]) -> str:
    """Render the grid and identify pairs that pass both recall gates."""
    baseline = next(
        (item for item in results
         if item.k1 == BASELINE_K1 and item.b == BASELINE_B),
        None,
    )
    lines = [
        "# BM25 tuning grid",
        "",
        "Chunk size 2000; public answered datasets; k=10; source-span "
        "IoU threshold 0.05. The baseline is k1=1.2, b=0.75. "
        "A pair qualifies only if both docs and code recall@5 are at least "
        "their baseline values.",
        "",
        "| k1 | b | Docs @1 | @3 | @5 | @10 | Code @1 | @3 | @5 | @10 | "
        "Search s | Both @5 pass? |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | --- |",
    ]
    for item in results:
        passes = (
            baseline is not None
            and item.docs[5] >= baseline.docs[5] - 1e-12
            and item.code[5] >= baseline.code[5] - 1e-12
        )
        lines.append(
            f"| {item.k1:.1f} | {item.b:.2f} | "
            f"{item.docs[1]:.3f} | {item.docs[3]:.3f} | "
            f"{item.docs[5]:.3f} | {item.docs[10]:.3f} | "
            f"{item.code[1]:.3f} | {item.code[3]:.3f} | "
            f"{item.code[5]:.3f} | {item.code[10]:.3f} | "
            f"{item.seconds:.2f} | {'yes' if passes else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run and save the full grid without changing retrieval defaults."""
    args = _parser().parse_args()
    try:
        index = bm25.load_index(args.index_dir)
        if index.get("max_chunk_size") != 2000:
            raise ValueError("BM25 grid requires a 2000-character index")
        docs = load_json(args.docs_dataset, RagDataset)
        code = load_json(args.code_dataset, RagDataset)
        results: list[GridResult] = []
        for k1 in K1_VALUES:
            for b in B_VALUES:
                start = time.perf_counter()
                docs_scores = _score(docs, args.index_dir, "docs", k1, b)
                code_scores = _score(code, args.index_dir, "code", k1, b)
                seconds = time.perf_counter() - start
                results.append(GridResult(
                    k1, b, docs_scores, code_scores, seconds
                ))
                print(
                    f"k1={k1:.1f} b={b:.2f}: docs@5="
                    f"{docs_scores[5]:.3f}, code@5={code_scores[5]:.3f}",
                    flush=True,
                )
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        with args.report_path.open("w", encoding="utf-8") as file:
            file.write(_render(results))
        print(f"Saved {args.report_path}", flush=True)
        return 0
    except Exception as exc:
        detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"Error: {detail}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
