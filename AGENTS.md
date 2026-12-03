# Evaluation experiments

Use `eval/factoid_qa_eval/preprocessing.py`, `generation.py`, and `evaluation.py`
for all new experiments on the ten factoid QA datasets. Do not add separate
per-dataset entrypoints. Generation and evaluation load one pinned Hugging Face
release, record its checksums, and enforce the real GPU smoke gate before a full
run. Preserve existing immutable job snapshots when changing this interface.

# Shared 8k training

FCP uses `train/preprocessing.py` and `train/train.py`. Vanilla, Co-LMLM and KLLM
use the same two filenames under `baseline/{vanilla,colmlm,kllm}/`. Keep those
folders limited to thin method entrypoints. Maintain shared download, restoration,
tokenization, fragment alignment, packing, training and recovery code once in
`_training/`; do not copy it into baseline folders. Preserve method-specific
representations and losses. Runtime changes must be published, pinned and pass
applicable real-worker/eight-GPU save/resume smoke before a full experiment.
