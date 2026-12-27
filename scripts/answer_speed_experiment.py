"""Measure answer quality and latency for CPU generation settings."""

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.compare_answers import (  # noqa: E402
    _quote,
    _sample_questions,
    ends_mid_sentence,
    token_overlap_f1,
)
from src.generation import answerer  # noqa: E402
from src.models import AnsweredQuestion, MinimalSource  # noqa: E402
from src.retrieval import bm25  # noqa: E402


@dataclass(frozen=True)
class Setting:
    """Describe one CPU answer-generation setting."""

    name: str
    context_tokens: int
    new_tokens: int
    threads: int


@dataclass
class Measurement:
    """Hold one answer, elapsed time, and lexical overlap score."""

    answer: str
    f1: float
    seconds: float
    possible_truncation: bool
    error: str = ""


def _core_count() -> int:
    """Count CPUs available to this process."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _parser() -> argparse.ArgumentParser:
    """Accept paths and sample settings from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--docs-dataset", type=Path,
        default=Path(
            "data/datasets/AnsweredQuestions/dataset_docs_public.json"
        ),
    )
    parser.add_argument(
        "--code-dataset", type=Path,
        default=Path(
            "data/datasets/AnsweredQuestions/dataset_code_public.json"
        ),
    )
    parser.add_argument("--index-dir", type=Path,
                        default=Path("data/processed"))
    parser.add_argument(
        "--report-path", type=Path,
        default=Path("data/output/reports/answer_speed.md"),
    )
    parser.add_argument("--model-name", default=answerer.DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count-per-set", type=int, default=10)
    parser.add_argument(
        "--settings", default="baseline,short",
        help="Comma-separated names: baseline,short,cores,tight",
    )
    return parser


def _render(
    settings: list[Setting],
    samples: list[tuple[str, AnsweredQuestion, list[MinimalSource]]],
    measurements: dict[str, list[Measurement]],
    seed: int,
    load_seconds: float,
    model_name: str,
) -> str:
    """Render all available measurements as a Markdown report."""
    lines = [
        "# CPU answer speed comparison",
        "",
        f"Seed {seed}; {len(samples)} answered questions; "
        f"model {model_name}; model load {load_seconds:.2f} s.",
        "All settings use the final B context strategy and default system "
        "prompt. Time excludes model loading and search.",
        "F1 is rough token overlap, not factual correctness. The ending flag "
        "requires manual review for lists and code blocks.",
        "",
        "| Setting | Context tokens | Max new tokens | Threads | Answers | "
        "Mean F1 | Mean s/answer | Possible truncations |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for setting in settings:
        values = measurements.get(setting.name, [])
        count = len(values)
        mean_f1 = sum(item.f1 for item in values) / count if count else 0
        mean_time = (
            sum(item.seconds for item in values) / count if count else 0
        )
        flags = sum(item.possible_truncation for item in values)
        lines.append(
            f"| {setting.name} | {setting.context_tokens} | "
            f"{setting.new_tokens} | {setting.threads} | {count} | "
            f"{mean_f1:.3f} | {mean_time:.2f} | {flags} |"
        )
    lines.extend(["", "## Per-question answers", ""])
    for index, (kind, question, _) in enumerate(samples):
        lines.extend([
            f"### {index + 1}. {kind}: {question.question_id}",
            "",
            "**Question**", "",
            _quote(question.question), "",
            "**Gold**", "",
            _quote(question.answer), "",
        ])
        for setting in settings:
            values = measurements.get(setting.name, [])
            if index >= len(values):
                continue
            result = values[index]
            lines.extend([
                f"**{setting.name}** — F1 {result.f1:.3f}, "
                f"{result.seconds:.2f} s, ending flag "
                f"{result.possible_truncation}",
                "",
                _quote(result.answer), "",
            ])
            if result.error:
                lines.extend([f"Error: {result.error}", ""])
    return "\n".join(lines) + "\n"


def _save(
    path: Path,
    settings: list[Setting],
    samples: list[tuple[str, AnsweredQuestion, list[MinimalSource]]],
    measurements: dict[str, list[Measurement]],
    seed: int,
    load_seconds: float,
    model_name: str,
) -> None:
    """Write an updated report after each generated answer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write(
            _render(
                settings, samples, measurements, seed, load_seconds,
                model_name,
            )
        )


def main() -> int:
    """Run the fixed sample under baseline and faster CPU settings."""
    args = _parser().parse_args()
    try:
        if args.count_per_set <= 0:
            raise ValueError("count-per-set must be positive")
        rng = random.Random(args.seed)
        docs = _sample_questions(args.docs_dataset, args.count_per_set, rng)
        code = _sample_questions(args.code_dataset, args.count_per_set, rng)
        samples: list[
            tuple[str, AnsweredQuestion, list[MinimalSource]]
        ] = []
        for kind, questions in (("docs", docs), ("code", code)):
            for question in questions:
                sources = bm25.search(
                    question.question, 5, args.index_dir, kind
                )
                samples.append((kind, question, sources))
        baseline_threads = torch.get_num_threads()
        core_threads = _core_count()
        available = [
            Setting("baseline", 3000, 512, baseline_threads),
            Setting("short", 2000, 256, baseline_threads),
            Setting("cores", 2000, 256, core_threads),
            Setting("tight", 2000, 200, core_threads),
        ]
        names = [name.strip() for name in args.settings.split(",")]
        settings = [item for item in available if item.name in names]
        if len(settings) != len(names):
            raise ValueError("Unknown or repeated setting name")
        start = time.perf_counter()
        answerer._load_model(args.model_name)
        load_seconds = time.perf_counter() - start
        results: dict[str, list[Measurement]] = {}
        for setting in settings:
            torch.set_num_threads(setting.threads)
            values: list[Measurement] = []
            results[setting.name] = values
            print(
                f"Setting {setting.name}: context {setting.context_tokens}, "
                f"new {setting.new_tokens}, threads {setting.threads}",
                flush=True,
            )
            for kind, question, sources in samples:
                start = time.perf_counter()
                error = ""
                try:
                    generated = answerer.answer(
                        question.question, sources, args.model_name,
                        setting.context_tokens, setting.new_tokens,
                    )
                except Exception as exc:
                    generated = ""
                    error = str(exc).splitlines()[0]
                elapsed = time.perf_counter() - start
                measurement = Measurement(
                    generated,
                    token_overlap_f1(generated, question.answer),
                    elapsed,
                    ends_mid_sentence(generated),
                    error,
                )
                values.append(measurement)
                print(
                    f"{kind} {len(values)}/{len(samples)}: "
                    f"{elapsed:.2f}s F1={measurement.f1:.3f}",
                    flush=True,
                )
                _save(
                    args.report_path, settings, samples, results,
                    args.seed, load_seconds, args.model_name,
                )
        print(_render(
            settings, samples, results, args.seed, load_seconds,
            args.model_name,
        )
              .split("## Per-question answers")[0], flush=True)
        return 0
    except Exception as exc:
        detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        print(f"Error: {detail}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
