# Evaluation experiments

Use `eval/factoid_qa_eval/preprocessing.py`, `generation.py`, and `evaluation.py`
for all new experiments on the ten factoid QA datasets. Do not add separate
per-dataset entrypoints. Generation and evaluation load one pinned Hugging Face
release, record its checksums, and enforce the real GPU smoke gate before a full
run. Preserve existing immutable job snapshots when changing this interface.
