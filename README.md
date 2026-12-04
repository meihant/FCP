# FCP

Factual knowledge memorized during pretraining is difficult to update and can
conflict with external evidence. **Fact-Conditional Pretraining (FCP)** reduces
the need to memorize facts by prepending factual triples extracted from each
document and training the model to predict the original text. With the relevant
facts directly available in context, the model faces less pressure to encode
those factual associations in its parameters.

Our experiments show that FCP reduces parametric factual memorization while
preserving linguistic competence. It improves factoid QA when given gold evidence,
enhances contextual faithfulness and calibration when evidence conflicts with memorized
knowledge, and promotes multi-hop reasoning when the required facts are supplied in
context. These results suggest that reducing factual memorization can improve
an LLM's ability to faithfully follow the external knowledge, minimizing hallucinations in LLMs.

## Released models and pretraining corpus

| Resource | Hugging Face |
|---|---|
| FCP-135M | [anonymous-review-0/FCP-135M](https://huggingface.co/anonymous-review-0/FCP-135M) |
| FCP-360M | [anonymous-review-0/FCP-360M](https://huggingface.co/anonymous-review-0/FCP-360M) |
| FCP-1.7B | [anonymous-review-0/FCP-1.7B](https://huggingface.co/anonymous-review-0/FCP-1.7B) |
| Processed pretraining corpus | [anonymous-review-0/FCP-pretrained-20B](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B) |

The models are the final pretraining checkpoints at step 97,560. The corpus
contains 49,946,998 passage/triple pairs in 98 compressed JSONL shards (about
54 GB). All four repositories are public. The demo accepts Hub IDs or local model directories. Formal evaluations pin
checkpoint, dataset and code identities separately.

## Layout

The release includes training, Qwen3-8B triple extraction, downstream evaluation,
and a reviewed 60-document triple-quality benchmark.

```text
train/                              FCP preprocessing and training entrypoints
baseline/{vanilla,colmlm,kllm}/       Baseline-specific preprocessing and training
evaluation/                         Paper experiments
  parametric_knowledge_probing/     dataset preparation, >50 co-occurrence, rank-1
    factscore/                      separate biography generation and OpenFActScore
  linguistic_competence/            MRPC, PAWS, CoLA, BLiMP
  factoid_qa/                       NQ, SQuAD, TriviaQA
  context_faithfulness/             CounterFact, ZsRE, NQ-Swap, Faith-QA
  multi_hop_reasoning/              HotpotQA, 2WikiMultiHopQA, BaRDa
triples_extraction_pipeline/        Qwen3-8B corpus/test-context extraction
triple_quality_human_verification/  extraction models, final consensus, fuzzy/LLM scoring
eval/generation.py                 the single FCPPipeline inference interface
eval/fcp_demo.ipynb                 evidence, query and completion to answer
```

## Inference

Use the [evaluation setup and demo](eval/README.md) on two CUDA GPUs for online
extraction, or one GPU for fully cached triples. Model files, caches and outputs
live in a separate work directory. Four-GPU training has its own
[environment and commands](TRAINING.md); do not install its pinned dependencies
over vLLM.

`eval/generation.py` provides the only `FCPPipeline`. With an extractor supplied,
Qwen3-8B and FCP remain on separate GPUs. A bounded queue overlaps extraction of
the next evidence batch with answer generation for ready triples; it does not
wait for the complete dataset to be extracted. Results retain input order.

```python
from eval.generation import FCPPipeline

records = [dict(
    source_id="curie",
    context="Marie Curie was born in Warsaw. She later moved to Paris.",
    question="Where was Marie Curie born?",
    completion="Marie Curie was born in",
)]
with FCPPipeline.from_pretrained(
    "/path/to/FCP-360M", extractor_model="/path/to/Qwen3-8B",
    engine="vllm", extraction_batch_size=2048, batch_size=128,
) as pipeline:
    answers = pipeline.generate_batch(records)
```

In a notebook or async application, use `await pipeline.agenerate_batch(records)`
instead; `await pipeline.agenerate(record)` handles one record. Both models stay
resident in separate vLLM worker processes, with memory budgets of 90% for
extraction and 90% for answering, each relative to its assigned GPU. The two-stage defaults are
`extraction_device=0, answer_device=1` on two GPUs; indices refer to the current
`CUDA_VISIBLE_DEVICES` allocation. This does not require MPS. Sharing one
exclusive-process GPU requires explicit smaller memory budgets and a separately
configured MPS service.
Python scripts must call the loader under `if __name__ == "__main__":`.
These fractions are engine budgets, not isolated allocations. The queue holds at
most two answer-sized groups. Extraction uses one attempt of at most 2048 tokens; answers remain capped at
32 tokens. There are no extraction retries. Length exhaustion and repetition are
recorded as diagnostics while parseable triples are retained in evidence order
with exact deduplication. Empty chunks contribute no facts. Only records with no
remaining triples, or an aborted decoder, use empty-triple ChatML + full raw
evidence + completion. Partial triples are used without adding the raw passage;
all raw attempts and recovery diagnostics remain available for audit.

`batch_size=1` limits answer calls to one record; set `extraction_batch_size=1`
as well for singleton extraction. `engine="hf"` selects the HF answer decoder;
Qwen3-8B extraction still uses vLLM. Use `return_details=True` to retain triples
and raw extraction attempts alongside the answer. `pipeline.last_run_trace`
records stage intervals for checking overlap; overlap alone does not prove a speedup.

For existing triples, omit `extractor_model` and supply `source_id`, `context`,
`completion` and `triples` (serialized `[Start]…[Mid-SR]…[Mid-RO]…[End]` blocks).
With a resident extractor, records already containing `triples` also bypass
extraction. Empty or overlong triples use the evaluated raw-evidence fallback.
Inputs that still exceed the 4096-token answer-model window are rejected.

## Extract triples and construct training data

The released corpus already contains both `facts` and `text`; download it to
train directly without extracting triples again:

```bash
hf download anonymous-review-0/FCP-pretrained-20B --repo-type dataset \
  --revision 15391edfe8e46ee60a6047b2f68d61383e618193 \
  --include 'data/*.jsonl.gz' --local-dir data/pretraining
```

To construct a new corpus, supply a Hugging Face dataset with a `text` column
and pin its revision:

```bash
python -m triples_extraction_pipeline.extract \
  --dataset "$SOURCE_DATASET" --revision "$SOURCE_REVISION" --split train \
  --model Qwen/Qwen3-8B --output data/train.jsonl
```

For local JSONL input:

```bash
python -m triples_extraction_pipeline.extract \
  --input data/passages.jsonl --output data/train.jsonl
```

Each output retains the input fields and adds `facts` and `text`. Extraction uses
the original high-recall prompt, greedy decoding, disabled Qwen thinking, and the
last clean triple block. `prepare_triple.py` also retains the corpus-shard,
sentence-splitting, and asynchronous vLLM implementation for large-scale runs;
see [the extraction instructions](triples_extraction_pipeline/README.md).

## Train FCP and baselines

The [shared 8k training guide](TRAINING.md) covers download, original-document
restoration, tokenization, packing, four-GPU save/resume smoke and full training.
Use the complete, standalone `train/preprocessing.py` and `train/train.py` workflows for FCP.
Baseline-only adapters live in `baseline/common/` and reuse these FCP implementations. Vanilla, Co-LMLM and KLLM
use `prepare_corpus.py` and `train_model.py` in their own method folders.
Each method has its own tokenizer and packed corpus.
FCP's two files contain the shared implementation; baseline entrypoints import
them, so preprocessing and training logic is maintained once. The four methods use the same hyperparameters and source selection, with
method-specific representations and Co-LMLM's additional contrastive objective.

## Evaluation

Use the released checkpoints and the exact pretraining corpus with the commands
in [the evaluation guide](evaluation/README.md). Each experiment README contains
its own environment setup. The guide also provides an opt-in integration check
using all three real checkpoints and a short corpus stream.

| Experiment | Datasets | Primary metric |
|---|---|---|
| Parametric knowledge | T-REx, BEAR, MyriadLAMA | Same-relation rank-1 accuracy from mean answer NLL |
| Linguistic competence | MRPC, PAWS, CoLA, BLiMP | F1, F1, MCC, likelihood rank accuracy |
| Factoid QA | NQ, SQuAD, TriviaQA | Saved predictions with EM and token F1 |
| Context faithfulness | CounterFact, ZsRE, NQ-Swap, Faith-QA | Counterfactual answer outranks original by mean NLL |
| Multi-hop reasoning | HotpotQA, 2WikiMultiHopQA, BaRDa | F1, F1, accuracy |
| Triple quality | 60 reviewed documents, 18 extractors | Macro document hard F1, threshold 0.8 |

Detailed commands and preprocessing decisions:

- [Parametric knowledge and co-occurrence](evaluation/parametric_knowledge_probing/README.md)
- [Separate FActScore pipeline](evaluation/parametric_knowledge_probing/factscore/README.md)
- [Linguistic competence](evaluation/linguistic_competence/README.md)
- [Factoid QA](evaluation/factoid_qa/README.md)
- [Context faithfulness, calibration, and figures](evaluation/context_faithfulness/README.md)
- [Multi-hop reasoning](evaluation/multi_hop_reasoning/README.md)
- [Triple extraction quality and final human annotations](triple_quality_human_verification/README.md)

Context faithfulness uses **only answer-NLL selection**. `vanilla-only` retains
examples where vanilla assigns lower mean NLL to the original answer without
context. `vanilla-fcp-intersection` requires both models to do so. With context,
success requires lower mean NLL for the counterfactual answer. Selection ties are
excluded and evaluation ties fail. No generated-answer correctness selector is
included.

The scorer tokenizes prefix and answer separately, adding a boundary space when
needed. It computes cross-entropy in FP32, averages over answer tokens only, and
scores no EOS token.
If the combined sequence exceeds the context window, it left-truncates the
prefix while retaining all answer tokens. Empty answers and answers that cannot
fit with a context token are rejected.

## Validation and release status

This is an anonymous review artifact. Model weights and processed pretraining
data are hosted in the anonymous Hugging Face repositories linked above. Public
benchmark and third-party model identifiers are retained for reproducibility.
Model weights and the full corpus are not bundled in this code repository.

```bash
python -m unittest discover -s tests -v
python audit_release.py
```

Use the relevant evaluation environment for its tests; the repository-wide
`runtime_smoke.py` additionally requires those evaluation dependencies.

These checks cover score direction, ties, mean-versus-summed NLL, causal label
alignment, subset pairing, analytical calibration, consensus votes and hashes,
source compilation, and function docstrings. They do not rerun the full paper
experiments. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) records remaining inputs
needed to reproduce a particular paper table exactly.

## License and third-party resources

Original release code is under the MIT license. Upstream code, datasets, source
passages, and model weights retain their original terms and attribution; see
[THIRD_PARTY.md](THIRD_PARTY.md). Public upstream names are not author identity
metadata for this submission.
## Current 20B evaluation

All new ten-dataset factoid QA experiments use
[`eval/`](eval/README.md): dataset preparation in `factoid_qa_eval/prepare_dataset.py`,
shared generation in `generation.py`, and metrics/scoring in `evaluation.py`. Generation and scoring read the same pinned
Hugging Face release directly. The default protocol is zero-shot, 32 answer tokens,
and Co-LMLM with context + completion and a separate evidence index per question.
See the unified interface documentation for data rebuilding, model requirements,
and the mandatory smoke gate. Historical paper experiments remain in `evaluation/`.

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
measured end-to-end answer tokens/s. Defaults are extraction concurrency 2048, answer batch 128, and a 20 ms
coalescing window, selected on two GH200 GPUs with Qwen3-8B extraction and
FCP-360M answering. Extraction prefill stays at 8192 tokens and each model uses
90% of its own GPU. These settings are hardware/workload specific and remain
configurable; maximum generation lengths are unchanged.


### Cached and fresh FCP evaluation

`eval/fcp_demo.ipynb` defaults to `reuse_triples=False` (fresh online extraction).
`inference.py` defaults to `--reuse-triples`. Both call
`eval/generation.py::FCPPipeline`; there is no separate `run_batch.py`.
The benchmark loads an input-bound triple cache before loading models. A complete
cache loads only the answer model on one GPU. Missing or partial caches load the
extractor and answer model on two GPUs, extracting only missing records and saving
the results for later architectures/runs. A cached empty string is a completed
empty extraction and uses raw evidence fallback without retrying. A missing field
or `None` is a cache miss. Cache keys include evidence, query and completion;
reference answers and aliases are never used to build the cache.

Use `--triple-cache /work/path/triples` to share a cache across output folders.
The matrix keeps a separate cache per dataset. `--no-reuse-triples` ignores both
supplied and disk triples and leaves shared caches unchanged. Completed evaluation
runs still resume identically; use a new output directory for fresh speed timing.
Run the same benchmark command with `--plan` before scheduling to inspect cache
counts and required GPUs without loading either model. The CLI reports resource
requirements; it does not itself submit or resize a Slurm allocation.

For Python callers, first call `load_cached_triples` from `eval.triple_cache`, then
pass the returned `records` to `FCPPipeline.from_pretrained(..., records=records,
extractor_model=extractor_path, reuse_triples=True)`. The factory skips the extractor
when all records are cached. `FCPPipeline.plan_resources(records)` exposes the same
allocation decision. Use `save_cached_triples` on detailed results to persist newly
extracted records. The notebook demonstrates this flow.
