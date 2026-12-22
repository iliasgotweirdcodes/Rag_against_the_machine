"""Pydantic data contracts for questions, sources, and results."""

from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class MinimalSource(BaseModel):
    """Identify a character range in a source file."""

    file_path: str
    first_character_index: int
    last_character_index: int

    @model_validator(mode="after")
    def validate_range(self) -> "MinimalSource":
        """Reject negative or reversed character ranges."""
        if self.first_character_index < 0 or self.last_character_index < 0:
            raise ValueError("Character indexes must be nonnegative")
        if self.last_character_index < self.first_character_index:
            raise ValueError("Last character index must follow first")
        return self


class UnansweredQuestion(BaseModel):
    """Hold a question and its unique identifier."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Add a reference answer and ground-truth sources."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Hold answered or unanswered questions from a dataset file."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Hold retrieved source locations for one question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Add a generated answer to search results."""

    answer: str


class StudentSearchResults(BaseModel):
    """Hold batch search results and the requested result count."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Hold batch results with generated answers."""

    search_results: list[MinimalAnswer]
    k: int
