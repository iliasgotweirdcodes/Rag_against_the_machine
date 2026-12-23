*This project has been created as part of the 42 curriculum by ilel-hla.*

# RAG against the machine

## Description

This project answers questions about the vLLM 0.10.1 source tree. It indexes code and documentation, retrieves exact source locations with BM25, and uses `Qwen/Qwen3-0.6B` to write answers grounded in those locations. The command line interface follows the subject's Pydantic JSON formats.

## Instructions

Install [uv](https://docs.astral.sh/uv/), place the vLLM 0.10.1 tree at `data/raw/vllm-0.10.1/`, and run `uv sync` from the repository root. The dependency lock uses the PyTorch CPU wheel index, so CUDA packages are unnecessary. Model weights are downloaded when generation is first used; allow several gigabytes of free space for the environment, cache, and weights.

Run `make lint` for flake8 and mypy, or `make test` for the local tests. `make run ARGS="search 'your question' -k 5"` invokes the CLI. `make debug ARGS="search 'your question'"` starts it under pdb. `make clean` removes Python caches.

All commands accept the subject's `--option` and `-option` forms. Inputs and output directories can be overridden with CLI options. Run commands from the repository root so relative source paths retain the required `data/raw/vllm-0.10.1/...` prefix.

## System architecture

`index` reads textual corpus files and stores chunks and an SQLite FTS5 index under `data/processed/`. `search` and `search_dataset` query that index and emit source paths with exclusive end character offsets. `answer` and `answer_dataset` reopen the source slices and pass a bounded prompt to Qwen. `evaluate` calculates recall against the answered dataset for local iteration. The official evaluator remains external to this project.

## Chunking strategy

Python files split near top level definitions and decorators. Markdown and other text files split near headings. Both strategies keep the original text exactly, including CRLF newlines, and split long lines when needed. Every emitted span is at most the configured size, and indexing rejects a size over 2000 characters. The stored positions obey `text[first_character_index:last_character_index]`.

## Retrieval method

The index keeps complete identifiers and their snake case and camel case components. File paths are tokenized too. SQLite FTS5 ranks matching chunks with BM25, weighting path terms three times as much as body terms. Search returns up to `k` source locations; it returns an empty list when no indexed term matches. The index is persisted, so later searches do not repeat ingestion.

## Performance analysis

On the supplied public datasets, indexing 2,712 text files produced 17,146 chunks in **93.10 s**. Search took **32.78 s** for 100 docs questions and **27.74 s** for 99 code questions, or **60.52 s** in total. The local evaluator, using same-file character range IoU of at least 0.05, measured:

| Dataset | Recall@1 | Recall@3 | Recall@5 |
| --- | ---: | ---: | ---: |
| Docs public (100) | 0.660 | 0.810 | **0.830** |
| Code public (99) | 0.606 | 0.788 | **0.828** |

These scores are from `src.evaluation`; the official evaluator may differ. With `k=5`, recall@10 is the same as recall@5 because only five results were saved.

## Design decisions

SQLite FTS5 provides an on disk BM25 implementation and avoids loading the whole corpus for each query. Tokenized file paths improve retrieval of named APIs and modules. Answers are generated only from reopened source slices; missing context produces an explicit fallback. Large corpus files, the generated index, model weights, and outputs are excluded from Git.

## Challenges faced

The reference spans use Python character positions, so reading with newline conversion would shift offsets in CRLF files. The indexer opens files with `newline=""` to preserve original characters. Identifier names also differ from natural language questions, so tokenization retains both whole names and their components. The default PyPI Torch build pulled CUDA packages on Linux; the lock now selects CPU wheels.

## Example usage

```bash
uv sync
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How are pending requests scheduled?" -k 5
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json -k 5 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src answer "How are pending requests scheduled?" -k 5
uv run python -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Docs and code public datasets share filenames with any corresponding private datasets. Keep outputs scoped by dataset as shown above to avoid overwriting them.

## Resources

- [SQLite FTS5 documentation](https://www.sqlite.org/fts5.html), including BM25 ranking.
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index), for tokenization, chat templates, and generation.
- [Pydantic documentation](https://docs.pydantic.dev/), for JSON data validation.
- [uv documentation](https://docs.astral.sh/uv/), for reproducible dependency management.
- The project's subject PDF for CLI, model, output, and evaluation requirements.

AI assistance was used to audit the scaffold against the subject and implement chunking, lexical retrieval, generation, tests, and this README. Public dataset runs and local recall calculations were used to check the implementation.
