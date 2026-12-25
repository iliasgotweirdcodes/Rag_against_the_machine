"""Write a reproducible Markdown profile of the public question datasets."""

import html
import json
import random
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "data/datasets"
REPORT = PROJECT_ROOT / "data/output/reports/dataset_exploration.md"
SPAN_BINS = (
    (0, 0), (1, 100), (101, 250), (251, 500), (501, 1000),
    (1001, 1500), (1501, 2000), (2001, None),
)


def _average(values: list[int]) -> str:
    return f"{statistics.mean(values):.1f}" if values else "n/a"


def _percentile(values: list[int], percent: float) -> int:
    ordered = sorted(values)
    return ordered[round((len(ordered) - 1) * percent)]


def _counts(counter: Counter[str]) -> str:
    return ", ".join(f"`{key}` {count}" for key, count in
                     counter.most_common()) or "none"


def _source_text(source: dict[str, Any]) -> str:
    path = PROJECT_ROOT / source["file_path"]
    try:
        with path.open("r", encoding="utf-8", errors="replace",
                       newline="") as file:
            text = file.read()
    except OSError as exc:
        return f"[Cannot read source: {exc}]"
    first = source["first_character_index"]
    last = source["last_character_index"]
    if not 0 <= first <= last <= len(text):
        return f"[Invalid span {first}:{last}; file length {len(text)}]"
    return text[first:last]


def build_report() -> tuple[str, str]:
    """Read all dataset JSON files and return report and console summary."""
    files = sorted(DATASETS.rglob("*.json"))
    lines = ["# Dataset exploration", "",
             "Offsets use the exclusive end convention: "
             "`text[first_character_index:last_character_index]`. "
             "Text uses UTF-8 replacement decoding and preserves newlines.",
             "", "## Question files", "",
             "| Dataset | Kind | Questions | Avg question characters | "
             "Avg sources/question |", "|---|---|---:|---:|---:|"]
    console = []
    answered: list[dict[str, Any]] = []
    all_sources: list[dict[str, Any]] = []
    by_kind: dict[str, list[dict[str, Any]]] = {"docs": [], "code": []}
    per_question_sources: Counter[str] = Counter()
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        questions = payload["rag_questions"]
        kind = "docs" if "docs" in path.name else "code"
        is_answered = path.parent.name == "AnsweredQuestions"
        source_counts = [len(item.get("sources", [])) for item in questions]
        question_lengths = [len(item["question"]) for item in questions]
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        avg_sources = _average(source_counts) if is_answered else "n/a"
        lines.append(f"| `{relative}` | {kind}, "
                     f"{'answered' if is_answered else 'unanswered'} | "
                     f"{len(questions)} | {_average(question_lengths)} | "
                     f"{avg_sources} |")
        console.append(f"{relative}: {len(questions)} {kind} questions; "
                       f"avg length {_average(question_lengths)}")
        if is_answered:
            answered.extend(questions)
            for item in questions:
                per_question_sources[str(len(item["sources"]))] += 1
                all_sources.extend(item["sources"])
                by_kind[kind].extend(item["sources"])

    spans = [source["last_character_index"] -
             source["first_character_index"] for source in all_sources]
    average_sources = _average([len(item["sources"]) for item in answered])
    lines.extend(["", "## Answered source spans", "",
                  f"Answered questions: **{len(answered)}**; "
                  f"sources: **{len(all_sources)}**.", "",
                  "Sources per answered question: "
                  f"{_counts(per_question_sources)}; "
                  f"average **{average_sources}**.", "",
                  f"Span length: min **{min(spans)}**, median "
                  f"**{_percentile(spans, 0.5)}**, 90th percentile "
                  f"**{_percentile(spans, 0.9)}**, max **{max(spans)}** "
                  "characters.", "", "| Span characters | Sources |",
                  "|---|---:|"])
    for low, high in SPAN_BINS:
        count = sum(length >= low and (high is None or length <= high)
                    for length in spans)
        label = f"{low}+" if high is None else f"{low}–{high}"
        lines.append(f"| {label} | {count} |")

    lines.extend(["", "## Answer source locations", "",
                  "The top-level folder is the first folder below "
                  "`data/raw/<corpus version>/`.", ""])
    for kind, sources in (("all", all_sources), *by_kind.items()):
        extensions: Counter[str] = Counter()
        folders: Counter[str] = Counter()
        for source in sources:
            path = Path(source["file_path"])
            extensions[path.suffix.lower() or "[none]"] += 1
            folder = path.parts[3] if len(path.parts) > 4 else "[root]"
            folders[folder] += 1
        lines.extend([f"### {kind}", "",
                      f"Extensions: {_counts(extensions)}.", "",
                      f"Top-level folders: {_counts(folders)}.", ""])

    lines.extend(["## Ten random answered examples", "",
                  "Random seed: `42`; sampled without replacement.", ""])
    for number, item in enumerate(random.Random(42).sample(answered, 10), 1):
        lines.extend([f"### {number}. {item['question']}", "",
                      f"Dataset answer: {item['answer']}", ""])
        for source in item["sources"]:
            start = source["first_character_index"]
            end = source["last_character_index"]
            lines.extend([f"Source: `{source['file_path']}` "
                          f"`[{start}:{end}]` ({end - start} characters)",
                          "", "<pre>", html.escape(_source_text(source)),
                          "</pre>", ""])
    summary = "\n".join(console + [
        f"Answered sources: {len(all_sources)}; span range "
        f"{min(spans)}–{max(spans)} characters.",
        f"Report: {REPORT.relative_to(PROJECT_ROOT).as_posix()}",
    ])
    return "\n".join(lines), summary


def main() -> None:
    """Save the report under data/output/reports and print its summary."""
    report, summary = build_report()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
