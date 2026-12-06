# Baseline generation entrypoints (2026-12-06)

Latest user explicitly requests generation.py in each baseline directory. Keep
baseline/{vanilla,kllm,colmlm}/generation.py as method-specific entrypoints that
reuse eval/generation.py for decoding, smoke checks, resume integrity and scoring.
This supersedes the older rule reserving the generation.py filename for eval/.
Do not duplicate shared pipelines or change submitted immutable runtimes.

# Repository layout (2026-12-05)

Keep only playground.ipynb and inference.py as root usage entrypoints.
FCP training and its dependencies live under train/. Keep baseline/ unchanged at the repository root.
Tests, triple quality evaluation, and release audit tools live under archive/. Keep READMEs minimal and use Conda setup.

# Root inference entrypoint (2026-12-04)

The public batch evaluation entrypoint is root inference.py. The notebook and
batch evaluation use eval/generation.py::FCPPipeline. Notebook defaults to fresh
extraction; inference.py defaults to cache reuse and loads both models only when
records are missing triples. Frozen historical runtimes remain unchanged.

# Evaluation exact-duplicate merging and simple demo setup (2026-12-03)

For evaluation only, merge triples in evidence order and keep the first occurrence
of each exactly identical block. Use exact string equality, with no case,
whitespace or semantic normalization. A retried chunk contributes only its last
nonempty attempt; retain raw attempts. Do not change training's no-dedup policy.
The notebook uses the same shared extractor. Its editable configuration needs
only Hub IDs or local model directories, without manual revision SHA fields.
Formal experiments still pin their source, model and data versions.
The portable matrix scheduler belongs in eval/benchmark.py
and delegates to the existing shared preparation, generation and scoring code.

# Entry point names and shared extractor tokenizer (2026-12-03)

Reserve generation.py and evaluation.py for eval/, and train.py and preprocessing.py
for train/. Elsewhere use descriptive names such as prepare_dataset.py,
prepare_evidence.py, prepare_corpus.py, train_model.py, retrieval.py and
retrieval_validation.py. This supersedes older repeated baseline entry point names.
Apply this to current canonical code and future work; preserve immutable runtimes.
Use Qwen3-8B's own tokenizer for new query-guided extraction chunks. Do not load a
separate Qwen3.5 tokenizer or silently reuse representations from its old policy.
The demo uses anonymous-review-0/FCP-360M; formal 20B experiments keep the registered
meihant/AnonymousModel-mht checkpoint identities. Their weights are not identical.

# Shared evaluation pipelines (latest user instruction, 2026-12-03)

Keep reusable extraction, generation, metrics and runtime helpers directly under
eval/. factoid_qa_eval/ owns only dataset-specific preprocessing and protocol/release
configuration. The demo and benchmark must call the same implementations, including
query-guided extraction, input fallback and the 32-token greedy cached decoder.
Do not duplicate pipelines in notebooks or modify immutable job snapshots.

# Name modules by responsibility (latest user instruction, 2026-12-03)

Use distinct, descriptive filenames for different responsibilities. In FCP,
train/common/corpus_preparation.py owns shared training-corpus download, document
restoration, aligned splitting, tokenization and packing. The shared distributed
loop and checkpoint/recovery logic live in train/common/distributed_training.py.
Keep FCP-specific entrypoints train/preprocessing.py and train/train.py. Reuse the
same filename across method folders only when the files serve the same role.
Do not force different internal functions into repeated preprocessing.py/train.py
filenames. This supersedes the earlier fixed-filename requirement for common
modules. The training-only common/ boundary and English function documentation
requirements remain in force.

# Training-only common directory (latest user instruction, 2026-12-03)

This supersedes the earlier share/ and shared-file location rules. Put genuinely
reusable training and training-data preprocessing functions in FCP/train/common/.
Name its modules by purpose, using corpus_preparation.py and distributed_training.py. Do not put
inference, evaluation, notebook helpers, or method-specific baseline logic there.
Keep substantive FCP workflows in train/preprocessing.py and train/train.py;
baseline-specific behavior belongs in baseline/<method>/. Keep evaluation code
under eval/ and method-specific inference under its method directory. Do not keep
a repository-root share/ or _training/ runtime. Reuse common code without copies.
Use meaningful action/object function names and English purpose/input/output
documentation for every function. Publish minimal necessary files, reference
pinned third-party sources, and keep README setup and calls concise.

# Evaluation experiments

Use `eval/factoid_qa_eval/prepare_dataset.py`, `eval/generation.py`, and `eval/evaluation.py`
for all new experiments on the ten factoid QA datasets. Do not add separate
per-dataset entrypoints. Generation and evaluation load one pinned Hugging Face
release, record its checksums, and enforce the real GPU smoke gate before a full
run. Preserve existing immutable job snapshots when changing this interface.

# Shared 8k training

Canonical FCP entrypoints are train/preprocessing.py and train/train.py. Training-only
common helpers live in train/common/. Baselines own their preprocessing and training
entrypoints under baseline/<method>/. Keep frozen experiment snapshots unchanged.
Publish and pin code changes, then pass the applicable actual-worker and eight-GPU
save/resume smoke before any full experiment.
