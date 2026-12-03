# Evaluation

All new experiments on NQ, TriviaQA, SQuAD, SealQA, HotpotQA, 2WikiMultiHopQA,
CounterFact, zsRE, NQ-Swap, and FaithfulnessQA use the unified
[factoid QA interface](factoid_qa_eval/README.md).

- `factoid_qa_eval/preprocessing.py`: original sources → processed benchmark → HF release.
- `factoid_qa_eval/generation.py`: pinned HF release → smoke-gated generation.
- `factoid_qa_eval/evaluation.py`: same HF release → independently recomputed scores.

The former ten dataset-specific directories are removed. Previous releases remain
available in Git history; existing submitted jobs use their frozen snapshots.
Run CPU regression checks with `python -B -m unittest discover -s eval/tests -v`.
They supplement the mandatory actual GPU smoke test.
