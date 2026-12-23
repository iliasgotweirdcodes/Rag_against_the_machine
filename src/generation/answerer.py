"""Grounded local answer generation with Qwen3-0.6B."""

from functools import lru_cache
from pathlib import Path
from typing import Any

from src.models import MinimalSource

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> tuple[Any, Any]:
    """Load and cache tokenizer and CPU model only when answering."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model.eval()
        return tokenizer, model
    except (ImportError, OSError, ValueError) as exc:
        raise ValueError(
            f"Cannot load generation model {model_name}: {exc}"
        ) from exc


def _source_text(source: MinimalSource) -> str:
    """Read a source range and validate that it lies in the file."""
    path = Path(source.file_path)
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read source {path}: {exc}") from exc
    start, end = source.first_character_index, source.last_character_index
    if not 0 <= start <= end <= len(content) or end - start > 2000:
        raise ValueError(f"Invalid source range for {path}: {start}:{end}")
    return content[start:end]


def answer(question: str, sources: list[MinimalSource],
           model_name: str = DEFAULT_MODEL) -> str:
    """Generate a concise answer using only retrieved, budgeted context."""
    if not question.strip():
        return "Please provide a question."
    if not sources:
        return ("I could not find relevant source material "
                "to answer this question.")
    tokenizer, model = _load_model(model_name)
    max_context = min(
        getattr(model.config, "max_position_embeddings", 4096), 4096
    )
    budget = max(256, max_context - 384)
    header = ("Answer the question using only the source excerpts below. "
              "If the excerpts do not contain the answer, say so. "
              "Be concise and cite relevant file paths.\n\n")
    context = ""
    for source in sources:
        snippet = f"[{source.file_path}:{source.first_character_index}]\n"
        snippet += _source_text(source) + "\n\n"
        if len(tokenizer.encode(
            header + context + snippet + question
        )) > budget:
            break
        context += snippet
    if not context:
        return "The retrieved excerpts exceed the model's context budget."
    prompt = header + context + "Question: " + question + "\nAnswer:"
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=budget)
    import torch
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=256,
                                do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    generated = output[0][inputs["input_ids"].shape[1]:]
    result: str = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return result or "The model did not produce an answer from these sources."
