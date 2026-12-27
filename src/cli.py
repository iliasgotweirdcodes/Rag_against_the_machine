"""Python Fire commands for the RAG scaffold."""

from pathlib import Path
from uuid import uuid4

from tqdm import tqdm

from src import evaluation
from src.generation import answerer
from src.io_utils import ensure_writable_directory, load_json, save_json
from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retrieval import bm25

MAX_K = 100
HAD_ERROR = False


def _check_positive(value: int, name: str) -> None:
    """Require a positive integer option."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _check_k(k: int) -> None:
    """Require a practical positive result count."""
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an integer between 1 and {MAX_K}")


def _check_query(query: str) -> str:
    """Reject an empty question before searching or loading a model."""
    question = str(query).strip()
    if not question:
        raise ValueError("query must not be empty")
    return question


def _output_path(directory: Path, input_path: str) -> Path:
    """Reuse the input filename with a JSON extension."""
    return directory / f"{Path(input_path).stem}.json"


def _report_error(error: Exception) -> None:
    """Print a short CLI error without a traceback."""
    global HAD_ERROR
    HAD_ERROR = True
    detail = str(error).splitlines()[0] if str(error) else type(error).__name__
    print(f"Error: {detail}")


class Cli:
    """Expose the six project commands to Python Fire."""

    def index(
        self,
        max_chunk_size: int = 2000,
        input_dir: str = "data/raw",
        index_dir: str = "data/processed",
    ) -> None:
        """Build the index after validating the corpus path and options."""
        try:
            _check_positive(max_chunk_size, "max_chunk_size")
            corpus = Path(input_dir)
            if not corpus.is_dir():
                raise ValueError(f"Corpus directory not found: {corpus}")
            ensure_writable_directory(index_dir)
            bm25.build_index(corpus, Path(index_dir), max_chunk_size)
        except Exception as exc:
            _report_error(exc)

    def search(
        self,
        query: str = "",
        k: int = 10,
        index_dir: str = "data/processed",
    ) -> None:
        """Search the index for one question."""
        try:
            question = _check_query(query)
            _check_k(k)
            sources = bm25.search(question, k, Path(index_dir))
            if not sources:
                raise ValueError("No matching sources found")
            result = MinimalSearchResults(
                question_id=str(uuid4()),
                question=question,
                retrieved_sources=sources,
            )
            print(result.model_dump_json(indent=2))
        except Exception as exc:
            _report_error(exc)

    def search_dataset(
        self,
        dataset_path: str = (
            "data/datasets/UnansweredQuestions/dataset_docs_public.json"
        ),
        k: int = 10,
        save_directory: str = (
            "data/output/search_results/UnansweredQuestions"
        ),
        index_dir: str = "data/processed",
    ) -> None:
        """Search each dataset question and save validated results."""
        try:
            _check_k(k)
            dataset = load_json(dataset_path, RagDataset)
            directory = ensure_writable_directory(save_directory)
            bm25.load_index(Path(index_dir))
            results: list[MinimalSearchResults] = []
            for item in tqdm(dataset.rag_questions, desc="Searching"):
                question = _check_query(item.question)
                sources = bm25.search(
                    question, k, Path(index_dir),
                    "docs" if "_docs_" in Path(dataset_path).name else
                    "code" if "_code_" in Path(dataset_path).name else None,
                )
                results.append(
                    MinimalSearchResults(
                        question_id=item.question_id,
                        question=question,
                        retrieved_sources=sources,
                    )
                )
            output = _output_path(directory, dataset_path)
            save_json(
                output, StudentSearchResults(search_results=results, k=k)
            )
            print(f"Saved student_search_results to {output}")
        except Exception as exc:
            _report_error(exc)

    def answer(
        self,
        query: str = "",
        k: int = 10,
        index_dir: str = "data/processed",
        model_name: str = answerer.DEFAULT_MODEL,
        context_token_budget: int = answerer.DEFAULT_CONTEXT_TOKEN_BUDGET,
        max_new_tokens: int = answerer.DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        """Search and answer one question."""
        try:
            question = _check_query(query)
            _check_k(k)
            sources = bm25.search(question, k, Path(index_dir))
            if not sources:
                raise ValueError("No matching sources found")
            answer = answerer.answer(
                question, sources, model_name,
                context_token_budget, max_new_tokens,
            )
            result = MinimalAnswer(
                question_id=str(uuid4()),
                question=question,
                retrieved_sources=sources,
                answer=answer,
            )
            print(result.model_dump_json(indent=2))
        except Exception as exc:
            _report_error(exc)

    def answer_dataset(
        self,
        student_search_results_path: str = (
            "data/output/search_results/UnansweredQuestions/"
            "dataset_docs_public.json"
        ),
        save_directory: str = (
            "data/output/search_results_and_answer/UnansweredQuestions"
        ),
        model_name: str = answerer.DEFAULT_MODEL,
        context_token_budget: int = answerer.DEFAULT_CONTEXT_TOKEN_BUDGET,
        max_new_tokens: int = answerer.DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        """Generate answers for saved search results."""
        try:
            input_results = load_json(
                student_search_results_path, StudentSearchResults
            )
            directory = ensure_writable_directory(save_directory)
            output = _output_path(directory, student_search_results_path)
            checkpoint = output.with_suffix(".partial.json")
            answers: list[MinimalAnswer] = []
            if checkpoint.exists():
                saved = load_json(checkpoint, StudentSearchResultsAndAnswer)
                expected = input_results.search_results
                if (saved.k != input_results.k
                        or len(saved.search_results) > len(expected)
                        or any(
                            answer.question_id != item.question_id
                            or answer.question != item.question.strip()
                            or answer.retrieved_sources
                            != item.retrieved_sources
                            for answer, item in zip(
                                saved.search_results, expected
                            )
                        )):
                    raise ValueError(
                        f"Checkpoint does not match input: {checkpoint}"
                    )
                answers = saved.search_results
                print(
                    f"Resuming {len(answers)} completed answers "
                    f"from {checkpoint}"
                )
            pending = input_results.search_results[len(answers):]
            try:
                for item in tqdm(pending, desc="Answering"):
                    question = item.question.strip()
                    try:
                        _check_query(question)
                        text = answerer.answer(
                            question, item.retrieved_sources, model_name,
                            context_token_budget, max_new_tokens,
                        )
                    except Exception as exc:
                        _report_error(exc)
                        text = ""
                    answers.append(
                        MinimalAnswer(
                            question_id=item.question_id,
                            question=question,
                            retrieved_sources=item.retrieved_sources,
                            answer=text,
                        )
                    )
                    save_json(
                        checkpoint,
                        StudentSearchResultsAndAnswer(
                            search_results=answers, k=input_results.k
                        ),
                    )
            except KeyboardInterrupt:
                save_json(
                    checkpoint,
                    StudentSearchResultsAndAnswer(
                        search_results=answers, k=input_results.k
                    ),
                )
                _report_error(InterruptedError(
                    f"Interrupted; saved {len(answers)} answers "
                    f"to {checkpoint}"
                ))
                return
            save_json(output, StudentSearchResultsAndAnswer(
                search_results=answers, k=input_results.k
            ))
            checkpoint.unlink(missing_ok=True)
            print(f"Saved student_search_results_and_answer to {output}")
        except Exception as exc:
            _report_error(exc)

    def evaluate(
        self,
        student_search_results_path: str = (
            "data/output/search_results/UnansweredQuestions/"
            "dataset_docs_public.json"
        ),
        dataset_path: str = (
            "data/datasets/AnsweredQuestions/dataset_docs_public.json"
        ),
    ) -> None:
        """Print recall at the requested evaluation cutoffs."""
        try:
            results = load_json(
                student_search_results_path, StudentSearchResults
            )
            dataset = load_json(dataset_path, RagDataset)
            scores = evaluation.recall_scores(dataset, results)
            for k, score in scores.items():
                print(f"recall@{k}: {score:.3f}")
        except Exception as exc:
            _report_error(exc)
