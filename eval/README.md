# Evaluation

Open [fcp_demo.ipynb](../fcp_demo.ipynb), edit `evidence`, `query` and `completion`,
then run all cells on two CUDA GPUs. It uses the anonymous FCP-360M checkpoint and the shared extraction, fallback
and 32-token vLLM decoder. Formal 20B runs record their own checkpoint identity.
Model downloads and outputs default to `fcp-work` beside the clone.

From the repository root, with conda installed:

```bash
export FCP_WORK_DIR="${FCP_WORK_DIR:-$(pwd)/../fcp-work}"
export CONDA_PKGS_DIRS="$FCP_WORK_DIR/cache/conda"
export PIP_CACHE_DIR="$FCP_WORK_DIR/cache/pip"
export TMPDIR="$FCP_WORK_DIR/tmp"
mkdir -p "$TMPDIR"
conda create --prefix "$FCP_WORK_DIR/envs/eval" python=3.12 -y
conda activate "$FCP_WORK_DIR/envs/eval"
python -m pip install vllm accelerate jupyterlab
python -m pip install -e . --no-deps
jupyter lab fcp_demo.ipynb
```

Shared code lives directly in `eval/`: `query_guided_triple_extraction_pipeline.py`
extracts triples; `prepare_evidence.py` builds method representations;
`generation.py` runs generation; `evaluation.py` owns alias/group metrics and
scoring; `share.py` contains common runtime, prompt and checkpoint helpers.
`factoid_qa_eval/prepare_dataset.py` owns dataset preparation and release settings.
Extraction and 512-token chunking both use the Qwen3-8B tokenizer. Old FCP
representations must be rebuilt when their chunk-tokenizer hash or merge policy differs.
Chunk triples are merged in evidence order; only exactly identical blocks are
removed, keeping their first occurrence. No semantic normalization is used. A retried
chunk contributes only its last nonempty attempt; raw attempts remain available.

```bash
python eval/factoid_qa_eval/prepare_dataset.py --help
python eval/generation.py --dataset nq --method fcp --architecture smollm360m --checkpoint "$FCP_WORK_DIR/model" --extractor "$FCP_WORK_DIR/Qwen3-8B" --chunk-tokenizer "$FCP_WORK_DIR/tokenizer.json" --out "$FCP_WORK_DIR/nq-fcp"
python eval/evaluation.py "$FCP_WORK_DIR/nq-fcp/predictions.jsonl"
```

Batch evaluation reads a pinned golden-evidence HF release. Full generation
requires its own GPU smoke and resume check. CPU regression checks:
`python -B -m unittest discover -s eval/tests -v`.

Run all six Groundedness datasets, four architectures and four methods with:

```bash
python inference.py --config "$FCP_WORK_DIR/assets.json" --out "$FCP_WORK_DIR/results"
python inference.py --config "$FCP_WORK_DIR/assets.json" --out "$FCP_WORK_DIR/results" --collect
```

`assets.json` supplies local `models[architecture][method]` checkpoint paths,
`extractor` (Qwen3-8B directory), `ner_model` (Flair checkpoint), `vendor_src`
(the upstream Co-LMLM `src` directory) and `annotator_model`. Architecture keys
are `smollm360m`, `smollm135m`, `smollm17b`, `gemma1b`; method keys are
`vanilla`, `kllm`, `colmlm`, `fcp`. Optional `model_hashes` pins checkpoint files.
Use `--datasets nq` to schedule a single dataset independently. FCP extraction
and KLLM anonymization run once per dataset and are shared across architectures.
Existing preparation and generation entry points enforce real runtime smoke;
generation also checks resume before full evaluation. The collector reports
macro means only for complete six-dataset comparisons from the same release.

`FCPPipeline` in `eval/generation.py` is the only FCP inference interface. Supply
`extractor_model` to run the two resident stages through a bounded queue. Defaults:
Qwen3-8B extraction concurrency 2048 / 90% GPU-memory budget; FCP answer batch 128 / 90%.
The two engines use separate spawned worker processes to isolate vLLM global
state. The defaults `extraction_device=0, answer_device=1` assign separate GPUs within
`CUDA_VISIBLE_DEVICES`, without MPS. Memory budgets apply to each assigned GPU.
Sharing one exclusive-process GPU requires explicit smaller memory budgets and MPS.
Scripts must guard the loader with `if __name__ == "__main__":`.
Extraction has one 2048-token attempt, with no retry; answers use at most 32
tokens. There are no extraction retries. Length exhaustion and repetition are
recorded as diagnostics while parseable triples are retained in evidence order
with exact deduplication. Empty chunks contribute no facts. Only records with no
remaining triples, or an aborted decoder, use empty-triple ChatML + full raw
evidence + completion. Partial triples are used without adding the raw passage;
all raw attempts and recovery diagnostics remain available for audit.
Call `generate_batch(records)` in a script or `await agenerate_batch(records)`
in an existing event loop. Both return answers in input order. See the root
[Python example](../README.md#inference) for the evidence/query/completion schema.

Use `batch_size=1` for singleton answers and `extraction_batch_size=1` for singleton
extraction. `engine="hf"` selects the HF answer reference; install `flash-attn
--no-build-isolation` for that path. Extraction continues to use vLLM. Batch CLI
accepts `--engine hf` (`--backend` remains an alias). Other methods retain their
existing decoders. Backend identity is included in smoke/resume records; changing
backend requires a new output directory. Frozen experiments remain unchanged.

Extraction follows the [Qwen3 non-thinking decoding recommendations](https://huggingface.co/Qwen/Qwen3-8B#best-practices): temperature 0.7, top-p 0.8, top-k 20, min-p 0, and seed 42. Answer decoding remains greedy. Sampling reduces the observed greedy repetition failure; it does not guarantee perfect extraction.

Triple parsing tolerates wrappers, marker spacing/case, recoverable missing end markers, JSON and tuple/list/table forms. It keeps recoverable triples and skips individual unparseable entries without inventing fields. Canonical blocks retain their exact bytes; raw output and parser repair counts remain available for audit. Length exhaustion and repetition retain all parseable triples with ordered exact deduplication. Empty chunks contribute no triples; raw fallback applies only when no triples remain or decoding aborts. No extraction retries are made.


Triple reuse defaults to `True`: `FCPPipeline.from_pretrained(..., reuse_triples=True)`
uses the `triples` field supplied in each record, including cached empty results.
Missing triples are extracted when an extractor is attached. Load validated local
representation records before passing them to the pipeline; this flag does not
search arbitrary local files. With all representations available, omit
`extractor_model` to load only the answer model.

For online extraction timing, use `reuse_triples=False` with `extractor_model`.
This ignores supplied triples and old fallback flags and extracts every record
again. Detailed outputs record `reuse_triples` and per-record `reused_triples`.
The dataset generation and matrix CLIs expose `--reuse-triples` (default) and
`--no-reuse-triples`. The latter ignores shared/external representation caches and
builds fresh representations inside the run directory; resumes within that same
run reuse its completed work. Use a fresh output directory for each timing run.
Dataset answer timing remains answer-only; use the two-stage pipeline timer to
measure extraction plus answering. Report their answer tokens/s separately.

Extraction uses a continuously refilled request window: `extraction_batch_size`
is the maximum number of live chunk requests, not a barrier between batches.
A record enters the bounded answer queue as soon as all its chunks finish;
answers are returned in input order. One extraction thread owns the vLLM
engine, with explicit request abort on cancellation. `batch_size` caps each
answer batch. Benchmarks use `reuse_triples=False` and report generated answer
tokens divided by the wall time of both overlapping stages.

The two-stage answer worker coalesces ready records for at most 20 ms
(`answer_batch_wait_ms=20`). A full batch or end-of-input flushes immediately;
new arrivals do not reset the deadline. Set this option to zero to answer
without an extra coalescing wait. Answer-only inference has no coalescing delay.

Extraction prefetches native prompt IDs in bounded CPU batches of 32 while the
GPU decodes, and hands off records completed in the same engine step together.
The answer queue holds at most two answer-sized groups. Prompt text, token IDs,
sampling and fallback rules are preserved. `extraction_max_num_batched_tokens`
(default 8192) controls the extraction scheduler's per-iteration token budget;
`extraction_batch_size` controls live requests. Tune these together with
`batch_size`, `answer_batch_wait_ms`, and `extraction_memory_utilization` using
measured end-to-end answer tokens/s. Published defaults are conservative; a
benchmark's saved best configuration is specific to its hardware and workload.


Root `inference.py` is the canonical batch entrypoint. It defaults to cache reuse;
the notebook defaults to fresh extraction. Use `--plan` before allocating GPUs:
all cached records require only the answer model (one GPU), while any missing
records require both resident models (two GPUs). Partial caches extract only
missing inputs. Use `--triple-cache` to share caches across runs; `--no-reuse-triples`
ignores them for fresh timing. Default answer coalescing is 20 ms. See the root
README for cache bindings and resource-planning details.

## Benchmark data and singleton timing

The default data source is the Hugging Face Dataset repository
[`meihant/factoid_qa_benchmarks_for_base_model`](https://huggingface.co/datasets/meihant/factoid_qa_benchmarks_for_base_model).
Each subset is a root Parquet file with a `test` split. The loader resolves `main`
to one immutable commit before evaluation, preserves all seven fields and row
ordering, and records file and record hashes. Use `--revision <commit>` for a
reproducible rerun; offline use requires an immutable commit. Legacy JSON bundles
remain readable with explicit model repository, revision, and prefix arguments.

For a serial full-NQ end-to-end speed comparison:

```bash
python inference.py --speed --config assets.json --out speed_results \
  --datasets nq --architectures smollm360m --methods vanilla kllm colmlm fcp \
  --batch-size 1 --no-reuse-triples
```

The methods run sequentially in separate processes, each with 128 excluded
warmup requests. Each measured request finishes preprocessing, generation and
restoration before the next starts. Results report total generated answer
tokens divided by total request seconds, excluding startup, warmup, scoring
and file I/O. FCP includes fresh extraction; Co-LMLM includes fresh index
construction and native Hugging Face lookup decoding. The other answer models
use vLLM. KLLM and FCP use separate GPUs for preprocessing and answers; Vanilla
and Co-LMLM use one GPU. These backend/resource differences are recorded.

To evaluate FCP-360M on the four Faithfulness datasets through the same interface:

```bash
python inference.py --config assets.json --out faithfulness_results \
  --datasets counterfact zsre nq_swap faithfulnessqa \
  --methods fcp --architectures smollm360m --revision <published-data-commit>
```

Use the same selection with `--collect` to report the four dataset scores and
`faithfulness_macro_percent`. A partial group never receives a group macro score.
The default selection remains the six Groundedness datasets.

For an explicitly approved rerun of the unchanged FCP pipeline, `--skip-smoke`
skips the repeated GPU smoke, resume probe, warmup and greedy-repeat preflight.
Data/model identity checks, generation output validation and scoring remain active.
The receipt records `smoke_skipped: true` and `smoke_passed: false`; this is not
a new GPU validation result. Other runs keep their existing smoke checks.
