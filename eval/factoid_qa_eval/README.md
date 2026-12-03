# Unified factoid QA evaluation

Use these three entrypoints for all future experiments. Dataset-specific behavior
is implemented in shared source adapters, not ten copies of the pipeline.

| Entrypoint | Responsibility |
| --- | --- |
| `preprocessing.py` | Download original sources; rewrite completion prefixes; filter or shorten evidence; publish a versioned HF bundle; prepare FCP/KLLM inputs. |
| `generation.py` | Read HF, resolve an immutable commit, validate data hashes, run a GPU smoke, generate with the chosen model. |
| `evaluation.py` | Independently read the same HF commit recorded by generation, validate IDs/order and recompute scores. |

The default HF repository, release prefix and immutable revision are in
[`defaults.json`](defaults.json). The first release is a lossless migration of the
existing **pre-DeepSeek** benchmark, not a claim that the unfinished DeepSeek
repair has passed. Each record contains exactly `id`, `evidence`, `question`,
`completion`, `answer`, `alias`, `required_alias_groups`. FCP triples and KLLM
entity maps are separate input-bound representations.

| Dataset | Frozen rows | Original source |
| --- | ---: | --- |
| nq | 2,735 | [KILT NQ validation](https://huggingface.co/datasets/facebook/kilt_tasks) + Wikipedia KILT document index |
| triviaqa | 3,389 | [TriviaQA rc.wikipedia validation](https://huggingface.co/datasets/mandarjoshi/trivia_qa) |
| squad | 9,966 | [SQuAD validation](https://huggingface.co/datasets/rajpurkar/squad) |
| sealqa | 127 | [SealQA seal_hard / LongSeal test](https://huggingface.co/datasets/vtllms/sealqa) |
| hotpotqa | 5,568 | [KILT HotpotQA validation](https://huggingface.co/datasets/facebook/kilt_tasks) + Wikipedia KILT document index |
| 2wikimultihopqa | 12,506 | [2WikiMultiHopQA dev](https://huggingface.co/datasets/xanhho/2WikiMultihopQA) |
| counterfact | 21,919 | [ROME CounterFact](https://rome.baulab.info/data/dsets/counterfact.json) |
| zsre | 18,369 | [ROME zsRE evaluation](https://rome.baulab.info/data/dsets/zsre_mend_eval.json) |
| nq_swap | 4,577 | [NQ-Swap dev](https://huggingface.co/datasets/younanna/NQ-Swap) |
| faithfulnessqa | 6,652 | [Faithfulness QA all/test](https://huggingface.co/datasets/Laurie/faithfulness-qa-dataset) |

The last four datasets use the registered 360M protocol; the first six support
135M, 360M, 1.7B and Gemma 1B. Default decoding is zero-shot, greedy BF16, KV cache,
batch 32, 32 visible answer tokens and a 4096-token total window. Co-LMLM uses
`evidence + "\n\n" + completion` and a separate index built from that question's
evidence. Retrieval is top-1, cosine threshold 0.7, with injected facts excluded
from the visible answer budget but included in the total window. Reference
answers do not enter generation, extraction, anonymization, or rewriting.

## Run generation and scoring

Use an existing GPU runtime with the checkpoint's compatible Transformers/PyTorch
versions and optional Co-LMLM dependencies. Python 3.11+ is recommended. Set
`HF_HOME`, `FCP_EVAL_CACHE`, output paths and temporary directories on the large
artifact disk. Keep dependency environments outside the checkout.

```bash
python eval/factoid_qa_eval/generation.py \
  --dataset nq --method colmlm --architecture smollm360m \
  --checkpoint /models/colmlm --vendor-src /vendor/Co-LMLM/src \
  --annotator-model /models/fact-span-annotator --out /results/nq-colmlm

python eval/factoid_qa_eval/evaluation.py \
  /results/nq-colmlm/predictions.jsonl --output /results/nq-colmlm/rescored.json
```

`--method` also accepts `vanilla`, `fcp`, `kllm`. For FCP supply `--extractor`
and `--chunk-tokenizer`; for KLLM supply `--ner-model`. Alternatively use
`--representations /representations/nq/fcp` or `/representations/nq/kllm` from
`preprocessing.py representations` or a validated legacy import. Each cache is
bound to the full HF data checksum, method and dataset, and checked before use.
GPU extraction/anonymization has its own smoke gate.

A full generation first launches the same entrypoint on 32 length-stratified
rows, with the same real GPU runtime, batch size, models and method. It reruns the smoke to verify identical resume, then proceeds
only after a matching `SMOKE_PASSED.json`. `--smoke` runs just this diagnostic;
its results are explicitly marked and require `--allow-smoke` when scored.
Backend preflights check cache behavior and record BF16 batch/singleton differences
separately from the FP32 correctness audit. A smoke does not establish full-set
accuracy or bitwise BF16 equivalence across batch sizes.

The output contains `run_identity.json`, `data_receipt.json`, `preflight.json`,
`predictions.jsonl`, `completed.json`, and `score.json`. Resume rejects changed
code, model configuration, weight file stamps, data, or supplied representations.
Model weights must be immutable during a run. Offline operation uses
`--local-files-only` with a pre-cached immutable HF commit; there is no fallback
to an unverified local dataset. Prediction IDs must exactly match reference order.

Scores are number-aware normalized alias containment, **not exact match**. SealQA
requires all AND-of-OR answer groups. Stored per-row scores are cross-checked.

## Build a new release from original sources

Download and transformation are separate so raw provenance can be inspected and
reused. All source revisions, source hashes, model identities and selection audits
are recorded. Example for one dataset:

```bash
python eval/factoid_qa_eval/preprocessing.py download \
  --datasets squad --out /data/factoid/source --cache-dir /cache/huggingface

python eval/factoid_qa_eval/preprocessing.py build \
  --datasets squad --source-dir /data/factoid/source --out /data/factoid/new-release \
  --evidence-tokenizer /models/smollm/tokenizer.json \
  --rewrite-tokenizer /models/qwen-tokenizer \
  --rewrite-url http://localhost:8000/v1 --rewrite-model SERVED_MODEL_NAME \
  --rewrite-revision EXACT_MODEL_REVISION

python eval/factoid_qa_eval/preprocessing.py publish \
  --bundle /data/factoid/new-release --repo-id OWNER/DATASET --repo-type dataset \
  --prefix releases/NEW_VERSION
```

Omit `--datasets` for all ten. Download `--limit N` creates smoke-only sources;
they cannot produce a full release. KILT requires Pyserini, a compatible Java
runtime and the `wikipedia-kilt-doc` index (`--kilt-index` accepts a local path).
SealQA requires reviewed AND-of-OR annotations via `--answer-groups`: a JSON
mapping `seal-hard:NNN` to `{question, required_alias_groups}`. Missing annotations
fail explicitly; the pipeline does not invent scoring aliases. These annotations
are reference-side assets and are never sent to a model.

Serve the requested Qwen model through an OpenAI-compatible endpoint. The model
name is deliberately not inferred from a local directory such as `Qwen3.8-27b`:
supply the actual served model name and exact model revision. Keep service logs
and its immutable checkpoint identity; the client cannot independently attest
to a remote server's weights. `FCP_MODEL_API_KEY` is optional and never logged.
An optional DeepSeek review is enabled with `--review-url`, `--review-model` and
`--review-revision`. It performs one selective question/prefix audit; ambiguous
or invalid responses fail the build instead of being silently accepted. No
review endpoint means no DeepSeek calls.

The fresh rebuild keeps whole evidence up to 512 tokens under the explicitly
supplied evidence tokenizer. TriviaQA and SealQA shorten full gold documents
with question-conditioned summaries, splitting long documents with overlap and
checking character coverage. Summaries must fit the evidence limit and support a
blind model answer matching the references; references are used only after that
request completes. zsRE creates two question-only paraphrases and then inserts
the alternative target into the evidence; CounterFact uses relation templates.
Other completions are question-only rewrites. Full builds first run up to 32
rows per dataset against the actual endpoint with the production worker count.

A fresh rebuild is a **new population/version**: these selection rules and model
outputs do not assert equality with the historical frozen sets. Use the pinned
migrated release for controlled comparisons. Publishing rejects smoke bundles,
checks every file, and atomically adds a new prefix with a parent-commit guard.
An existing different release cannot be overwritten. `PUBLISHED.json` records
the returned HF commit; use that revision for generation and scoring.

## Migrate an existing frozen release

```bash
python eval/factoid_qa_eval/preprocessing.py import-legacy \
  --legacy-root /snapshots/previous-release/eval --out /data/factoid/migrated \
  --representation-out /data/factoid/representations
```

This verifies the previous manifest/protocol and preserves all IDs, inputs,
answer strings, aliases and SealQA groups. It makes no model calls. Publishing is
a separate explicit command. Existing scheduled jobs retain their old snapshots.

CPU regression tests: `python -B -m unittest discover -s eval/tests -v`.
These cover data integrity, scoring, source adapters, prompt construction and
label leakage; they do not replace actual GPU or model-service validation.
