# Evaluation experiments

Use `eval/factoid_qa_eval/preprocessing.py`, `generation.py`, and `evaluation.py`
for all new experiments on the ten factoid QA datasets. Do not add separate
per-dataset entrypoints. Generation and evaluation load one pinned Hugging Face
release, record its checksums, and enforce the real GPU smoke gate before a full
run. Preserve existing immutable job snapshots when changing this interface.

# Shared 8k training

`train/preprocessing.py` and `train/train.py` contain the actual FCP preprocessing
and training implementations. Keep common logic there, not in a separate runtime
directory. Baselines import these modules from `baseline/{vanilla,colmlm,kllm}/`
and may add their method-specific behavior. Keep `train/` limited to these two
Python files. Do not copy shared logic into baseline folders. Runtime changes must
be published, pinned and pass applicable real-worker/eight-GPU save/resume smoke
before a full experiment.
