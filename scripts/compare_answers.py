"""Compare four grounded answer prompts on fixed public question samples."""

import argparse
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation import answerer  # noqa: E402
from src.io_utils import load_json  # noqa: E402
from src.models import AnsweredQuestion, RagDataset  # noqa: E402
from src.retrieval import bm25  # noqa: E402

VARIANTS = ("A", "B", "C", "D")


@dataclass
class VariantResult:
    """Store one generated answer and its rough quality measurements."""

    answer: str
    f1: float
    seconds: float
    ends_mid_sentence: bool
    error: str = ""


@dataclass
class QuestionResult:
    """Store one sampled question, its gold answer, and variant outputs."""

    dataset: str
    question_id: str
    question: str
    gold_answer: str
    variants: dict[str, VariantResult] = field(default_factory=dict)


def token_overlap_f1(answer: str, gold: str) -> float:
    """Compute a case-insensitive bag-of-words overlap F1."""
    predicted = Counter(re.findall(r"\b\w+\b", answer.lower()))
    expected = Counter(re.findall(r"\b\w+\b", gold.lower()))
    if not predicted or not expected:
        return 0.0
    common = sum((predicted & expected).values())
    precision = common / sum(predicted.values())
    recall = common / sum(expected.values())
    return 2 * precision * recall / (precision + recall) if common else 0.0


def ends_mid_sentence(answer: str) -> bool:
    """Flag an answer without terminal sentence punctuation for review."""
    return bool(answer.strip()) and not bool(
        re.search(r"[.!?][\s\"')\]]*$", answer.strip())
    )


def _quote(text: str) -> str:
    """Format exact multiline text as a Markdown quotation."""
    return "\n".join("> " + line for line in text.splitlines()) or "> "


def render_report(
    rows: list[QuestionResult], seed: int, load_seconds: float,
    max_new_tokens: int, model_name: str,
) -> str:
    """Build a Markdown report from completed and partial measurements."""
    lines = [
        "# Answer comparison",
        "",
        f"Fixed seed: {seed}. Model: {model_name}. "
        f"Maximum new tokens: {max_new_tokens}.",
        "A and B use the baseline system prompt; C and D use the strict "
        "prompt and worked example.",
        "Token-overlap F1 is a rough lexical score, not a factual "
        "correctness judgment. Endings without terminal punctuation are "
        "flagged for manual review.",
        f"Model load time: {load_seconds:.2f} seconds.",
        "",
        "| Variant | Answers | Average token-overlap F1 | "
        "Average seconds/answer | Mid-sentence endings |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        values = [row.variants[variant] for row in rows
                  if variant in row.variants]
        count = len(values)
        average_f1 = sum(value.f1 for value in values) / count if count else 0
        average_time = (
            sum(value.seconds for value in values) / count if count else 0
        )
        incomplete = sum(value.ends_mid_sentence for value in values)
        lines.append(
            f"| {variant} | {count} | {average_f1:.3f} | "
            f"{average_time:.2f} | {incomplete} |"
        )
    lines.extend(["", "## Question-by-question results", ""])
    for number, row in enumerate(rows, 1):
        lines.extend([
            f"### {number}. {row.dataset} — {row.question_id}",
            "",
            "**Question**",
            "",
            _quote(row.question),
            "",
            "**Gold answer**",
            "",
            _quote(row.gold_answer),
            "",
        ])
        for variant in VARIANTS:
            if variant not in row.variants:
                continue
            result = row.variants[variant]
            lines.extend([
                f"**Variant {variant}** — F1 {result.f1:.3f}; "
                f"{result.seconds:.2f} s; "
                f"mid-sentence ending: {result.ends_mid_sentence}",
                "",
                _quote(result.answer),
                "",
            ])
            if result.error:
                lines.extend([f"Error: {result.error}", ""])
    return "\n".join(lines) + "\n"


def save_report(
    path: Path, rows: list[QuestionResult], seed: int,
    load_seconds: float, max_new_tokens: int, model_name: str,
) -> None:
    """Write a progress report that remains useful after interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write(
            render_report(
                rows, seed, load_seconds, max_new_tokens, model_name
            )
        )


def _sample_questions(
    path: Path, count: int, rng: random.Random,
) -> list[AnsweredQuestion]:
    """Select a repeatable sample from an answered dataset."""
    dataset = load_json(path, RagDataset)
    answered = [item for item in dataset.rag_questions
                if isinstance(item, AnsweredQuestion)]
    if len(answered) < count:
        raise ValueError(f"Need {count} answered questions in {path}")
    return rng.sample(answered, count)


def _parser() -> argparse.ArgumentParser:
    """Define configurable corpus, dataset, model, and report paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docs-dataset", type=Path,
        default=Path("data/datasets/AnsweredQuestions/"
                     "dataset_docs_public.json"),
    )
    parser.add_argument(
        "--code-dataset", type=Path,
        default=Path("data/datasets/AnsweredQuestions/"
                     "dataset_code_public.json"),
    )
    parser.add_argument("--index-dir", type=Path,
                        default=Path("data/processed"))
    parser.add_argument(
        "--report-path", type=Path,
        default=Path("data/output/reports/answer_comparison.md"),
    )
    parser.add_argument("--model-name", default=answerer.DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count-per-set", type=int, default=10)
    parser.add_argument(
        "--context-token-budget", type=int,
        default=answerer.DEFAULT_CONTEXT_TOKEN_BUDGET,
    )
    parser.add_argument("--max-new-tokens", type=int,
                        default=answerer.DEFAULT_MAX_NEW_TOKENS)
    return parser


def main() -> int:
    """Run all four variants and print and save their full answers."""
    args = _parser().parse_args()
    try:
        if args.count_per_set <= 0:
            raise ValueError("count-per-set must be positive")
        rng = random.Random(args.seed)
        docs = _sample_questions(args.docs_dataset, args.count_per_set, rng)
        code = _sample_questions(args.code_dataset, args.count_per_set, rng)
        bm25.load_index(args.index_dir)
        start = time.perf_counter()
        answerer._load_model(args.model_name)
        load_seconds = time.perf_counter() - start
        rows: list[QuestionResult] = []
        for label, sample in (("docs", docs), ("code", code)):
            for item in sample:
                sources = bm25.search(
                    item.question, 5, args.index_dir, label
                )
                row = QuestionResult(
                    dataset=label, question_id=item.question_id,
                    question=item.question, gold_answer=item.answer,
                )
                rows.append(row)
                print(f"\n[{label}] {item.question}", flush=True)
                print(f"Gold: {item.answer}", flush=True)
                for variant in VARIANTS:
                    start = time.perf_counter()
                    error = ""
                    try:
                        generated = answerer.answer(
                            item.question, sources, args.model_name,
                            args.context_token_budget,
                            args.max_new_tokens, variant,
                            prompt_style="comparison",
                        )
                    except Exception as exc:
                        generated = ""
                        error = str(exc).splitlines()[0]
                    seconds = time.perf_counter() - start
                    result = VariantResult(
                        answer=generated,
                        f1=token_overlap_f1(generated, item.answer),
                        seconds=seconds,
                        ends_mid_sentence=ends_mid_sentence(generated),
                        error=error,
                    )
                    row.variants[variant] = result
                    print(
                        f"{variant} ({seconds:.2f}s, F1 {result.f1:.3f}): "
                        f"{generated or '[empty]'}",
                        flush=True,
                    )
                    save_report(
                        args.report_path, rows, args.seed, load_seconds,
                        args.max_new_tokens, args.model_name,
                    )
        print("\nAverage token-overlap F1:", flush=True)
        for variant in VARIANTS:
            values = [row.variants[variant].f1 for row in rows]
            print(f"{variant}: {sum(values) / len(values):.3f}", flush=True)
        print(f"Saved {args.report_path}", flush=True)
        return 0
    except Exception as exc:
        detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"Error: {detail}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
