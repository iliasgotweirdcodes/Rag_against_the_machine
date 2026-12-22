"""Calculate per-question source recall at common retrieval cutoffs."""

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)


def source_matches(expected: MinimalSource, found: MinimalSource) -> bool:
    """Match two same-file spans when their IoU is at least 0.05."""
    if expected.file_path != found.file_path:
        return False
    intersection = min(
        expected.last_character_index, found.last_character_index
    ) - max(expected.first_character_index, found.first_character_index)
    if intersection <= 0:
        return False
    union = max(
        expected.last_character_index, found.last_character_index
    ) - min(expected.first_character_index, found.first_character_index)
    return intersection / union >= 0.05


def recall_scores(
    dataset: RagDataset, results: StudentSearchResults
) -> dict[int, float]:
    """Average each question's source recall at the top-k cutoffs."""
    predictions = {
        result.question_id: result.retrieved_sources
        for result in results.search_results
    }
    scores: dict[int, float] = {}
    for k in (1, 3, 5, 10):
        question_scores: list[float] = []
        for question in dataset.rag_questions:
            if not isinstance(question, AnsweredQuestion):
                raise ValueError("Evaluation dataset needs answered questions")
            retrieved = predictions.get(question.question_id, [])[:k]
            found_count = 0
            for expected in question.sources:
                if any(source_matches(expected, item) for item in retrieved):
                    found_count += 1
            count = len(question.sources)
            question_scores.append(found_count / count if count else 0.0)
        scores[k] = (
            sum(question_scores) / len(question_scores)
            if question_scores else 0.0
        )
    return scores
