"""Generate grounded answers with a cached CPU language model."""

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.models import MinimalSource

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_CONTEXT_TOKEN_BUDGET = 2000
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_VARIANT = "B"
BASELINE_SYSTEM_PROMPT = (
    "Answer only from the provided source context. Mention the relevant file "
    "or function in your answer. Be concise. If the context does not contain "
    "the answer, say that you cannot determine it from the context."
)
SYSTEM_PROMPT = (
    "Answer only from the provided source context. Start with a direct "
    "answer. "
    "For a how-to question, give the concrete command or steps from the "
    "highest-ranked relevant source before discussing optional features. "
    "Mention the relevant file or function. Be concise. If the context does "
    "not contain the answer, say so."
)
STRICT_SYSTEM_PROMPT = (
    "Answer the question directly in 2 to 4 sentences. Start with the answer. "
    "Use only the context. Name the relevant file, class, function, flag or "
    "setting from the context. If the context doesn't contain the answer, "
    "say so."
)
EXAMPLE_CONTEXT = "File: example_config.py\nDEFAULT_TIMEOUT = 30"
EXAMPLE_QUESTION = "What is the default timeout?"
EXAMPLE_ANSWER = "The default timeout is 30 in example_config.py."
NO_CONTEXT_ANSWER = "I cannot determine the answer from the retrieved context."


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> tuple[Any, Any]:
    """Load the tokenizer and model once, with weights placed on CPU."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer_factory: Any = AutoTokenizer
        model_factory: Any = AutoModelForCausalLM
        tokenizer: Any = tokenizer_factory.from_pretrained(model_name)
        model: Any = model_factory.from_pretrained(model_name)
        model.to("cpu")
        model.eval()
        generation_config = getattr(model, "generation_config", None)
        if generation_config is not None:
            generation_config.do_sample = False
            generation_config.temperature = 1.0
            generation_config.top_p = 1.0
            generation_config.top_k = 50
        return tokenizer, model
    except Exception as exc:
        detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise ValueError(
            f"Cannot load generation model {model_name}: {detail}"
        ) from exc


def _source_text(source: MinimalSource) -> str:
    """Read the exact source slice from disk and check its bounds."""
    path = Path(source.file_path)
    try:
        with path.open("r", encoding="utf-8") as file:
            content = file.read()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read source {path}: {exc}") from exc
    start, end = source.first_character_index, source.last_character_index
    if not 0 <= start <= end <= len(content):
        raise ValueError(f"Invalid source range for {path}: {start}:{end}")
    return content[start:end]


def merge_overlapping_sources(
    sources: list[MinimalSource],
) -> list[MinimalSource]:
    """Merge intersecting same-file ranges and retain best rank first."""
    by_file: dict[str, list[tuple[int, int, int]]] = {}
    for rank, source in enumerate(sources):
        by_file.setdefault(source.file_path, []).append(
            (source.first_character_index, source.last_character_index, rank)
        )
    merged: list[tuple[int, MinimalSource]] = []
    for path, intervals in by_file.items():
        intervals.sort()
        start, end, rank = intervals[0]
        for next_start, next_end, next_rank in intervals[1:]:
            if next_start < end:
                end = max(end, next_end)
                rank = min(rank, next_rank)
            else:
                merged.append((
                    rank, MinimalSource(
                        file_path=path, first_character_index=start,
                        last_character_index=end,
                    ),
                ))
                start, end, rank = next_start, next_end, next_rank
        merged.append((
            rank, MinimalSource(
                file_path=path, first_character_index=start,
                last_character_index=end,
            ),
        ))
    return [source for _, source in sorted(merged, key=lambda pair: pair[0])]


def _render_prompt(
    tokenizer: Any, context: str, question: str,
    variant: str = DEFAULT_VARIANT,
    prompt_style: str = "default",
) -> str:
    """Render the chosen chat prompt with Qwen thinking disabled."""
    strict = variant in {"C", "D"}
    if strict:
        system_prompt = STRICT_SYSTEM_PROMPT
    elif variant == "A" or prompt_style == "comparison":
        system_prompt = BASELINE_SYSTEM_PROMPT
    else:
        system_prompt = SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": system_prompt},
    ]
    if strict:
        messages.extend([
            {
                "role": "user",
                "content": (
                    f"Source context:\n{EXAMPLE_CONTEXT}\n"
                    f"Question: {EXAMPLE_QUESTION}"
                ),
            },
            {"role": "assistant", "content": EXAMPLE_ANSWER},
        ])
    if variant == "D":
        user_content = (
            f"Question: {question}\nSource context:\n{context}\n"
            f"Question: {question}"
        )
    else:
        user_content = f"Source context:\n{context}\nQuestion: {question}"
    messages.append({"role": "user", "content": user_content})
    rendered: str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return rendered


def _token_count(tokenizer: Any, text: str) -> int:
    """Count prompt tokens with the model tokenizer."""
    count: int = len(tokenizer.encode(text))
    return count


def answer(
    question: str,
    sources: list[MinimalSource],
    model_name: str = DEFAULT_MODEL,
    context_token_budget: int = DEFAULT_CONTEXT_TOKEN_BUDGET,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    variant: str = DEFAULT_VARIANT,
    prompt_style: str = "default",
) -> str:
    """Answer from ranked source slices within a configurable token budget."""
    if not question.strip():
        raise ValueError("query must not be empty")
    if context_token_budget <= 0 or max_new_tokens <= 0:
        raise ValueError("token limits must be positive integers")
    if variant not in {"A", "B", "C", "D"}:
        raise ValueError(f"Unknown answer variant: {variant}")
    if prompt_style not in {"default", "comparison"}:
        raise ValueError(f"Unknown prompt style: {prompt_style}")
    if not sources:
        return NO_CONTEXT_ANSWER

    tokenizer, model = _load_model(model_name)
    selected = (sources if variant == "A" else
                merge_overlapping_sources(sources[:3]))
    chunks = [f"File: {source.file_path}\n{_source_text(source)}"
              for source in selected]
    model_limit = getattr(model.config, "max_position_embeddings", 4096)
    prompt_limit = model_limit - max_new_tokens
    if prompt_limit <= 0:
        raise ValueError("max_new_tokens exceeds the model context length")

    # Sources arrive in rank order. Remove the least relevant until both
    # the context budget and the complete model prompt fit.
    while chunks:
        ordered = list(reversed(chunks)) if variant == "D" else chunks
        context = "\n\n".join(ordered)
        rendered = _render_prompt(
            tokenizer, context, question, variant, prompt_style
        )
        if (_token_count(tokenizer, context) <= context_token_budget
                and _token_count(tokenizer, rendered) <= prompt_limit):
            break
        chunks.pop()
    if not chunks:
        return NO_CONTEXT_ANSWER

    inputs = tokenizer(rendered, return_tensors="pt")
    import torch

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    result: str = tokenizer.decode(
        generated, skip_special_tokens=True
    ).strip()
    result = re.sub(r"<think>.*?</think>", "", result,
                    flags=re.DOTALL).strip()
    result = re.sub(r"<think>.*$", "", result,
                    flags=re.DOTALL).strip()
    return result or NO_CONTEXT_ANSWER
