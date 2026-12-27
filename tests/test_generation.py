"""Exercise answer generation with fake model and tokenizer objects."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from src.generation import answerer
from src.models import MinimalSource


class FakeTokenizer:
    """Provide predictable token counts and capture chat messages."""

    eos_token_id = 0

    def __init__(self) -> None:
        """Start without a rendered prompt."""
        self.messages: list[dict[str, str]] = []
        self.thinking: bool | None = None
        self.reply = "<think>hidden reasoning</think>Answer from file."

    def encode(self, text: str) -> list[int]:
        """Count whitespace-delimited words as tokens."""
        return [1] * len(text.split())

    def apply_chat_template(
        self, messages: list[dict[str, str]], tokenize: bool,
        add_generation_prompt: bool, enable_thinking: bool,
    ) -> str:
        """Render both roles and record the thinking option."""
        self.messages = messages
        self.thinking = enable_thinking
        return "\n".join(message["content"] for message in messages)

    def __call__(
        self, text: str, return_tensors: str
    ) -> dict[str, torch.Tensor]:
        """Return a CPU input tensor with the expected token length."""
        return {"input_ids": torch.ones((1, len(self.encode(text))),
                                        dtype=torch.long)}

    def decode(self, tokens: Any, skip_special_tokens: bool) -> str:
        """Return a reply that tests removal of a thinking block."""
        return self.reply


class FakeModel:
    """Capture deterministic generation options without loading weights."""

    def __init__(self) -> None:
        """Set a realistic model context size."""
        self.config = SimpleNamespace(max_position_embeddings=4096)
        self.options: dict[str, Any] = {}

    def generate(self, **options: Any) -> torch.Tensor:
        """Append one fake generated token to the input IDs."""
        self.options = options
        return torch.cat(
            (options["input_ids"], torch.tensor([[999]])), dim=1
        )

    def to(self, device: str) -> "FakeModel":
        """Accept the requested CPU placement."""
        assert device == "cpu"
        return self

    def eval(self) -> "FakeModel":
        """Accept evaluation mode."""
        return self


def test_answer_uses_ranked_context_and_strips_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the best source within budget and disable Qwen thinking."""
    first = tmp_path / "first.py"
    second = tmp_path / "second.py"
    first.write_text("alpha beta", encoding="utf-8")
    second.write_text("other " * 30, encoding="utf-8")
    sources = [
        MinimalSource(
            file_path=str(path), first_character_index=0,
            last_character_index=len(path.read_text(encoding="utf-8")),
        )
        for path in (first, second)
    ]
    tokenizer = FakeTokenizer()
    model = FakeModel()
    monkeypatch.setattr(
        answerer, "_load_model", lambda name: (tokenizer, model)
    )

    result = answerer.answer(
        "Which function?", sources, context_token_budget=10,
        max_new_tokens=12, variant="A",
    )

    assert result == "Answer from file."
    assert tokenizer.thinking is False
    assert tokenizer.messages[0]["role"] == "system"
    assert (
        answerer.BASELINE_SYSTEM_PROMPT
        in tokenizer.messages[0]["content"]
    )
    assert str(first) in tokenizer.messages[1]["content"]
    assert "alpha beta" in tokenizer.messages[1]["content"]
    assert str(second) not in tokenizer.messages[1]["content"]
    assert model.options["do_sample"] is False
    assert model.options["max_new_tokens"] == 12


def test_answer_without_sources_never_loads_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return a grounded fallback before attempting any download."""
    def fail_load(name: str) -> None:
        """Fail if this test tries to load model weights."""
        raise AssertionError("model should not load")

    monkeypatch.setattr(answerer, "_load_model", fail_load)
    assert answerer.answer("Question?", []) == answerer.NO_CONTEXT_ANSWER


def test_model_loading_error_is_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wrap a download or load error with the requested model name."""
    import transformers

    def fail_download(name: str) -> None:
        """Simulate an unavailable model without a network request."""
        raise OSError("download failed\nlong detail")

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        fail_download)
    answerer._load_model.cache_clear()
    with pytest.raises(
        ValueError, match="Cannot load generation model missing"
    ):
        answerer._load_model("missing")


def test_model_loader_reuses_cached_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Load a fake model once across two answer calls."""
    import transformers

    counts = {"tokenizer": 0, "model": 0}

    def fake_tokenizer(name: str) -> FakeTokenizer:
        """Count tokenizer loads without a download."""
        counts["tokenizer"] += 1
        return FakeTokenizer()

    def fake_model(name: str) -> FakeModel:
        """Count model loads without weights."""
        counts["model"] += 1
        return FakeModel()

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        fake_tokenizer)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        fake_model)
    answerer._load_model.cache_clear()
    try:
        first = answerer._load_model("fake/model")
        second = answerer._load_model("fake/model")
        assert first is second
        assert counts == {"tokenizer": 1, "model": 1}
    finally:
        answerer._load_model.cache_clear()


def test_merge_overlapping_sources_preserves_rank_and_union() -> None:
    """Merge transitive overlaps without duplicating a character."""
    original = [
        MinimalSource(file_path="best.py", first_character_index=0,
                      last_character_index=10),
        MinimalSource(file_path="other.py", first_character_index=0,
                      last_character_index=5),
        MinimalSource(file_path="best.py", first_character_index=8,
                      last_character_index=15),
        MinimalSource(file_path="best.py", first_character_index=14,
                      last_character_index=20),
    ]
    merged = answerer.merge_overlapping_sources(original)
    assert [(item.file_path, item.first_character_index,
             item.last_character_index) for item in merged] == [
        ("best.py", 0, 20), ("other.py", 0, 5),
    ]


def test_variant_d_places_best_merged_chunk_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeat the question and put deduplicated best context nearest it."""
    best = tmp_path / "best.py"
    other = tmp_path / "other.py"
    best.write_text("ABCDEFGHIJ", encoding="utf-8")
    other.write_text("unrelated", encoding="utf-8")
    sources = [
        MinimalSource(file_path=str(best), first_character_index=0,
                      last_character_index=6),
        MinimalSource(file_path=str(other), first_character_index=0,
                      last_character_index=9),
        MinimalSource(file_path=str(best), first_character_index=4,
                      last_character_index=10),
    ]
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        answerer, "_load_model", lambda name: (tokenizer, FakeModel())
    )
    answerer.answer("Question?", sources, variant="D")
    user = tokenizer.messages[-1]["content"]
    assert user.count("ABCDEFGHIJ") == 1
    assert user.index("unrelated") < user.index("ABCDEFGHIJ")
    assert user.count("Question: Question?") == 2
    assert tokenizer.messages[1]["content"].startswith("Source context:")
    assert tokenizer.messages[2]["role"] == "assistant"


def test_default_uses_b_context_and_howto_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use merged top-three context and the editable default prompt."""
    path = tmp_path / "server.md"
    path.write_text("serve model --api-key key", encoding="utf-8")
    sources = [
        MinimalSource(file_path=str(path), first_character_index=0,
                      last_character_index=12),
        MinimalSource(file_path=str(path), first_character_index=6,
                      last_character_index=25),
    ]
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(
        answerer, "_load_model", lambda name: (tokenizer, FakeModel())
    )
    answerer.answer("How do I serve it?", sources)
    assert tokenizer.messages[0]["content"] == answerer.SYSTEM_PROMPT
    assert tokenizer.messages[1]["content"].count("serve model") == 1

    answerer.answer(
        "How do I serve it?", sources, variant="B",
        prompt_style="comparison",
    )
    assert (
        tokenizer.messages[0]["content"]
        == answerer.BASELINE_SYSTEM_PROMPT
    )
