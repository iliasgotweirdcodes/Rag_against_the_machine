*This project has been created as part of the 42 curriculum by ilel-hla.*

# RAG against the machine

## Description

This project answers questions about the vLLM 0.10.1 source tree. It indexes code and documentation, retrieves character-accurate excerpts with BM25, and passes those excerpts to the local `Qwen/Qwen3-0.6B` language model for grounded answers. The `evaluate` command measures source recall against public reference spans.

## Instructions

Requires Python 3.10 or newer, `uv`, and the vLLM corpus at `data/raw/vllm-0.10.1/`. The first answer command downloads the model weights from Hugging Face. Generated indices, outputs, model weights, and the large raw corpus are excluded from Git.

```bash
uv sync
make lint
uv run python -m src index --max_chunk_size 2000
uv run python -m src search 'How do I load a LoRA adapter?' -k 5
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  -k 5 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src answer 'How do I load a LoRA adapter?' -k 5
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

All path options can be changed. `index` accepts `--input_dir` and `--index_dir`; `search` and `answer` accept `--index_dir`; `answer` and `answer_dataset` accept `--model_name`. Python Fire accepts both one and two leading dashes for named options. Dataset output uses the input dataset's filename in the requested directory. Scope output directories by `UnansweredQuestions` or `AnsweredQuestions` to avoid filename collisions.

## System architecture

`index` reads the corpus, chunks text, tokenizes code-aware terms, and persists BM25 postings under `data/processed/`. `search` and `search_dataset` load that index and rank chunks. `answer` and `answer_dataset` read the returned source slices, fit them into the model context, and generate a response. Results use the required Pydantic JSON contracts and preserve the original question IDs.

## Chunking strategy

Python files are grouped by lines, with preference for function, class, and decorator boundaries when starting overlapping windows. Markdown and other text files use heading and paragraph boundaries. Each window is at most the configured size; the CLI caps this at 2000 characters. Overlap is about one fifth of a window to reduce misses near boundaries. Offsets use Python's exclusive end slice convention and point into the original UTF-8 decoded file.

## Retrieval method

The index stores term frequencies and postings for every chunk. Tokenization keeps full identifiers and also splits `snake_case` and `camelCase`; filename and directory terms help find modules named in questions. BM25 scores use standard inverse document frequency and document-length normalization. Batch search applies a small scope preference based on the dataset filename (`docs` or `code`). The five highest scoring chunks become `MinimalSource` locations with the exact `data/raw/vllm-0.10.1/...` prefix.

## Performance analysis

Measured on the supplied public datasets at `k=5`:

| Dataset | Questions | Recall@1 | Recall@3 | Recall@5 |
| --- | ---: | ---: | ---: | ---: |
| Docs | 100 | 0.710 | 0.810 | 0.880 |
| Code | 99 | 0.636 | 0.798 | 0.838 |

Indexing 2,781 source files into 20,098 chunks took 16.39 seconds. In the exact command sequence above, docs batch search took 10.66 seconds and code batch search took 7.93 seconds (18.59 seconds total for 199 questions). A separate docs run took 4.19 seconds. A single Qwen answer was generated successfully on CPU. All 995 retrieved spans were checked for the required path prefix, valid file bounds, and width at most 2000 characters. `evaluate` counts a reference source found when a retrieved span in the same file has intersection-over-union at least 0.05, then averages per-question recall. These are public-set measurements, not private evaluation scores.

## Design decisions

The index is a compact local pickle loaded once per process, so batch retrieval can reuse it. Model imports and weights load only for answer generation, keeping indexing and retrieval light. CPU PyTorch is pinned via the `uv` package source to avoid CUDA dependencies on evaluation machines. Empty or unmatched queries return empty source lists; empty answer context receives a clear fallback answer.

## Challenges faced

Question text often uses prose while source code uses identifiers. Splitting identifiers while preserving their full form improved code matching. Long files also require precise chunk offsets; generating every chunk directly from original string slices avoids newline normalization and off-by-one errors. A CPU-specific PyTorch source keeps installation practical on campus hardware.

## Resources

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* — lexical ranking background.
- Python documentation, string slicing and text I/O — source layout and offset conventions.
- Hugging Face Transformers documentation — Qwen model loading and generation.
- Pydantic and Python Fire documentation — JSON contracts and CLI construction.
- The provided project subject PDF — required paths, command signatures, and recall formula.

AI assistance was used to review the subject requirements, implement the initial chunking, indexing, CLI, and generation code, and revise documentation. The implementation was checked with static analysis, tests, span validation, and public-dataset measurements.
