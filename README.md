*This project has been created as part of the 42 curriculum by ilel-hla.*

# RAG against the machine

## Description

This project answers questions about the vLLM 0.10.1 source tree. It builds a local BM25 index of code and documentation, retrieves exact character ranges, and asks Qwen/Qwen3-0.6B to answer from those ranges on CPU. Public answered datasets supply gold source spans for recall measurements. Answer quality is inspected separately because a retrieved source can still be misread.

## Instructions

Use Python 3.10 or newer and uv. Place the vLLM 0.10.1 tree under data/raw/vllm-0.10.1. The public question JSON files belong under data/datasets/AnsweredQuestions and data/datasets/UnansweredQuestions. The first generation command downloads Qwen weights into the Hugging Face cache if they are not already present. The CPU-only PyTorch index in pyproject.toml avoids CUDA wheels.

~~~bash
uv sync
make lint
make lint-strict
make test
uv run python -m src index --input_dir data/raw --index_dir data/processed --max_chunk_size 2000
uv run python -m src search "How do I configure the OpenAI-compatible server?" --k 5 --index_dir data/processed
uv run python -m src answer "How do I configure the OpenAI-compatible server?" --k 5 --index_dir data/processed
~~~

## Example usage

For the public docs dataset, search, score, and answer with these commands. Replace docs with code for the code dataset. Each input path and output directory is a CLI option.

~~~bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 --index_dir data/processed \
  --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
~~~

The answer commands also accept model_name, context_token_budget, and max_new_tokens. The default context budget is 2,000 tokens, the output limit is 256 new tokens, and the model is loaded once per process. A CLI answer includes every retrieved source location requested by k; generation reads at most the top three after merging overlap. Dataset answers preserve question IDs and use the StudentSearchResultsAndAnswer JSON contract. A failed question gets an empty answer while the batch continues. After each completed answer, answer_dataset atomically writes a `.partial.json` checkpoint beside its output. Ctrl+C keeps completed answers; rerunning with the same input resumes from the checkpoint.

One real CLI answer to the server question was:

> The OpenAI-Compatible Server allows you to serve models using an HTTP server that implements OpenAI's Completions and Chat APIs. To use it, you can install vLLM, start the server with the vllm serve command, and then use the server to interact with the model via an HTTP client.

That command returned five retrieved_sources entries with k=5. The generated answer above is model output, not a gold answer.

## System architecture

The index command discovers source-like files, chunks each file, tokenizes each chunk and its path, and saves posting lists plus source offsets in data/processed/bm25.pkl. Search loads that index once per process and ranks chunks with BM25. Search_dataset repeats this for each question and writes StudentSearchResults JSON. Evaluate compares retrieved and gold ranges. Answer and answer_dataset read the exact file slice for each chosen source, build a chat prompt, and call the cached CPU model with deterministic decoding and thinking disabled. The prompt text is held in named constants in src/generation/answerer.py.

## Chunking strategy

Python source is split into bounded line windows with preference for function, class, and decorator boundaries when choosing overlapping starts. Long individual lines are split at the character limit. Markdown and other text use headings and blank paragraphs as boundaries. Windows overlap by roughly one fifth of the size. Every returned span is an original Python string slice with an exclusive last index, so retrieval results can be read back with text[first:last] without normalization. The maximum accepted chunk size is 2,000 characters.

The following experiment used separate temporary indices and the public gold spans. It measured all four recall cutoffs at k=10 using the original BM25 parameters, k1=1.2 and b=0.75. The default 2,000-character index was rebuilt afterward. Times are wall-clock seconds on this machine.

| Chunk | Dataset | Chunks | Index MiB | Index s | Search s | Recall@1 | @3 | @5 | @10 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | Docs | 82,300 | 24.71 | 32.89 | 5.10 | 0.660 | 0.820 | 0.870 | 0.900 |
| 500 | Code | 82,300 | 24.71 | 32.89 | 8.37 | 0.576 | 0.788 | 0.848 | 0.909 |
| 1,000 | Docs | 40,735 | 18.24 | 29.74 | 3.42 | 0.710 | 0.820 | 0.860 | 0.920 |
| 1,000 | Code | 40,735 | 18.24 | 29.74 | 6.36 | 0.566 | 0.758 | 0.869 | 0.899 |
| 1,500 | Docs | 26,971 | 15.73 | 25.34 | 2.92 | 0.710 | 0.820 | 0.890 | 0.910 |
| 1,500 | Code | 26,971 | 15.73 | 25.34 | 4.56 | 0.596 | 0.778 | 0.818 | 0.909 |
| 2,000 | Docs | 20,098 | 14.15 | 28.32 | 2.98 | 0.710 | 0.810 | 0.880 | 0.910 |
| 2,000 | Code | 20,098 | 14.15 | 28.32 | 4.92 | 0.636 | 0.798 | 0.838 | 0.919 |

Smaller chunks help some code questions but add postings and search work. No tested size improved both docs and code recall@5 over 2,000, so 2,000 remains the default. The complete run is generated by scripts/chunk_size_experiment.py and saved under data/output/reports/chunk_size_experiment.md.

## Retrieval method

The tokenizer preserves full identifiers and splits snake_case and camelCase components. It removes common question stop words. The index adds the file stem three times and the parent directory once to help module and file-name queries. BM25 uses inverse document frequency log(1 + (N - df + 0.5)/(df + 0.5)) and the standard term-frequency and length-normalization factors. Batch search gives docs paths a 1.18 score multiplier for docs questions and Python files a 1.15 multiplier for code questions. The current defaults are k1=1.5 and b=0.75.

The grid in scripts/bm25_grid.py tested 12 pairs on all 100 docs and 99 code questions at chunk size 2,000. Both datasets had to maintain or improve recall@5 before changing a default:

| BM25 setting | Docs @1 | @3 | @5 | @10 | Code @1 | @3 | @5 | @10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original k1=1.2, b=0.75 | 0.710 | 0.810 | 0.880 | 0.910 | 0.636 | 0.798 | 0.838 | 0.919 |
| Selected k1=1.5, b=0.75 | 0.720 | 0.820 | 0.890 | 0.920 | 0.616 | 0.798 | 0.859 | 0.919 |

The selected pair improves both recall@5 values. Code recall@1 falls by 0.020, which is a trade-off to keep in mind. The full grid is saved under data/output/reports/bm25_grid.md.

## Performance analysis

A clean 2,000-character build indexed 2,781 files into 20,098 chunks in 12.47 s in the initial retrieval gate. The later chunk experiment took 28.32 s for its separate 2,000 index and 30.54 s to restore the default index. The final plain clone indexed the same files and chunks in 12.85 s with 327,068 KiB peak resident memory. Its 100 docs questions searched in 2.25 s, 99 code questions in 3.09 s, and an exactly 200-question input (the public 199 plus one repeated question) in 4.41 s at k=10 with 255,624 KiB peak resident memory. These times are below the subject's five-minute indexing and 90-second search limits on this machine. The final index file is 14,834,644 bytes; data/processed uses 15 MiB and .venv uses 1,014 MiB on disk.

Answer timing used the same fixed seed-42 sample of 10 docs and 10 code questions, Qwen on CPU, one model load, and the selected top-three context strategy. The model load took 22.06 s and is excluded below. F1 is rough token overlap with the gold answer, not factual accuracy.

| Answer setting | Context tokens | Max new tokens | Threads | Questions | Mean F1 | Mean s/answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 3,000 | 512 | 4 | 20 | 0.484 | 39.19 |
| Selected | 2,000 | 256 | 4 | 20 | 0.484 | 39.09 |
| Eight logical threads, stopped after a slow first answer | 2,000 | 256 | 8 | 1 | 0.254 | 195.63 |

On the same first question, one, two, and four threads took 80.36, 67.75, and 49.98 s in a separate probe. This CPU has four physical cores and eight logical threads; PyTorch's four-thread default performed best. A 1,000-token context lost an AWS Neuron answer entirely. Dynamic int8 quantization was slower and changed that answer. The selected settings preserve F1 on the full 20-question sample, but **the requested 10–12 seconds per answer was not reached on this machine**. The detailed answers and timings are in data/output/reports/answer_speed.md.

The final plain-clone five-question batch took 122.58 s total, or 24.52 s per question including one model load, with 4,895,820 KiB peak resident memory. All five answers were nonempty. This is a different sample from the 20-question speed experiment, so the means are not directly comparable.

The answer variant comparison ran on the same 20 questions at 384 new tokens. The top-three overlap-merged variant had the highest mean token-overlap F1, 0.490, versus 0.425 for the original five-chunk behavior. The default adds a general how-to instruction that made the server answer mention vllm serve. The comparison and its per-question outputs are in data/output/reports/answer_comparison.md.

The source recall scorer counts a gold source as found when a retrieved range in the same file has intersection-over-union at least 0.05. It averages the fraction of matched gold sources per question. Source recall does not measure whether the generated answer is correct.

## Fresh-clone walkthrough

I cloned local commit 4eeee47 into /tmp/rag-final-verified-cvBPKC without applying a patch. `uv sync` installed all 46 locked packages. I then copied data/raw and data/datasets from the working project. The following commands ran inside that clone:

~~~bash
uv run python -m src index --max_chunk_size 2000
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_code_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json
HF_HUB_OFFLINE=1 uv run python -m src answer_dataset --student_search_results_path data/output/five_docs.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
~~~

I copied the first five docs search results into `data/output/five_docs.json` before the answer command. The fresh index took 12.85 s. Recall@5 was 0.890 for docs and 0.859 for code. The answer batch produced five nonempty answers with their original IDs and ten retrieved sources each. `HF_HUB_OFFLINE=1` used the complete Qwen weights already present in the local Hugging Face cache; without that setting, a network lookup failed in the restricted sandbox. The connected moulinette was not run; these recall values are from the repository evaluator.

## Design decisions

The persisted posting index is loaded once per process, so batch search avoids repeated disk reads. Model imports and weights are lazy, so indexing does not pay generation startup costs. The CPU-only PyTorch package source prevents CUDA wheel downloads. Answer generation retains every retrieved source in the output but reads at most three ranked sources into its prompt. Overlapping same-file ranges are merged so their text appears only once. The system prompt asks for direct, source-grounded answers and concrete steps for how-to questions. Output is deterministic, and model errors return short CLI messages or empty per-question batch answers.

BM25 k1 changed only after the full public grid showed docs and code recall@5 both improved. The 2,000-character index stayed in place because smaller chunks did not improve both datasets together. The shorter generation limit is a modest resource saving with no measured F1 loss on the 20-question sample, although it did not materially reduce elapsed time.

## Challenges faced

The original server answer focused on an unrelated x-request-id header even though the first retrieved chunk contained the vllm serve command. Giving how-to instructions priority in the prompt fixed that example. A worked example in another tested prompt leaked into unrelated answers, so it was not selected. Token overlap can also reward a wrong exact value: a response saying trust_remote_code defaults to True scored highly although the gold answer is False.

Five hard answer failures from the comparison are:

| Question topic | Gold fact | Generated fact | Gold source in tuned top 10? |
| --- | --- | --- | --- |
| Multimodal model interface | SupportsMultiModal | BaseProcessingInfo | Rank 8 |
| Paged attention logits during qk_max | Raw query-key dot products before softmax | Normalized softmax values | Ranks 1, 2, 3 |
| CPU quantization | AWQ, GPTQ, compressed-tensor INT8 W8A8 | FP8 W8A8 | No |
| LLM trust_remote_code default | False | True | No |
| FlashInfer prepare device-copy skip | is_profile_run is True | supports_apply_weight_on_input is False | No |

These failures show two limits. The model can misread a retrieved source, as with logits, and lexical retrieval can miss a small config default or condition even at k=10. The tuning grid changes aggregate retrieval rather than patching individual questions.

## Resources

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*, for lexical ranking.
- Python documentation on text I/O, string slicing, and context managers, for source offsets.
- Hugging Face Transformers documentation and the Qwen3 model card, for chat templates and CPU generation.
- PyTorch documentation on CPU threading and dynamic quantization, for the measured runtime probes.
- Pydantic and Python Fire documentation, for validated JSON and the CLI.
- The provided 42 project subject, for command signatures, result contracts, and evaluation targets.

AI assistance helped implement and review the chunkers, BM25 index, CLI, generation prompt, experiments, tests, and documentation. The resulting code was checked with static analysis, tests, real model runs, source-span validation, and public dataset measurements. The retrieval and answer failures above were reviewed as part of that work.
