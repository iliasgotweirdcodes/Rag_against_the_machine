"""Grounded answer generation with the required Qwen model."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from src.models import MinimalSource


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> tuple[Any, Any]:
    """Load tokenizer and causal model once for a batch of questions."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()
        return tokenizer, model
    except Exception as exc:
        raise ValueError(f"Cannot load generation model {model_name}: {exc}")


def _context(source: MinimalSource) -> str:
    """Read an indexed slice with the original newline semantics."""
    try:
        with Path(source.file_path).open(
            "r", encoding="utf-8", newline=""
        ) as file:
            text = file.read()
    except (OSError, UnicodeError):
        return ""
    start = source.first_character_index
    end = source.last_character_index
    if not 0 <= start < end <= len(text):
        return ""
    return f"[{source.file_path}:{start}-{end}]\n{text[start:end]}"


def answer(
    question: str,
    sources: list[MinimalSource],
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Answer from retrieved source text within a bounded prompt budget."""
    if not question.strip():
        raise ValueError("Query must contain non-whitespace text")
    contexts = [_context(source) for source in sources]
    contexts = [context for context in contexts if context]
    if not contexts:
        return (
            "I could not find relevant source context to answer "
            "this question."
        )
    tokenizer, model = _load_model(model_name)
    instruction = (
        "Answer the question using only the supplied source excerpts. "
        "Explain the relevant behavior concisely and cite source paths. "
        "If the excerpts do not establish an answer, say so.\n\n"
    )
    prefix = f"Question: {question}\n\nSources:\n"
    budget = 3200
    used = len(tokenizer.encode(instruction + prefix))
    chosen: list[str] = []
    for context in contexts:
        tokens = tokenizer.encode(context + "\n\n")
        remaining = budget - used
        if remaining <= 0:
            break
        if len(tokens) > remaining:
            tokens = tokens[:remaining]
        selected = tokenizer.decode(tokens, skip_special_tokens=True)
        chosen.append(selected)
        used += len(tokens)
    messages = [{"role": "user", "content": instruction + prefix
                + "\n\n".join(chosen)}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True,
                            max_length=4096)
        output = model.generate(
            **encoded, max_new_tokens=256, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        generated = output[0][encoded["input_ids"].shape[-1]:]
        response: str = tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()
        return response or "The retrieved excerpts do not establish an answer."
    except Exception as exc:
        raise ValueError(f"Answer generation failed: {exc}") from exc
