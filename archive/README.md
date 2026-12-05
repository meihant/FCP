# Archived experiments

`evaluation/` contains the historical paper experiments and ablation training.
Its imports and commands now use `archive.evaluation`, for example:

```bash
python -m archive.evaluation.context_faithfulness.prepare --help
```

Run from the repository root after installing the appropriate archived experiment
requirements. See [the historical evaluation guide](evaluation/README.md).
Existing validation records retain their original paths and hashes as historical
evidence; they do not claim to validate this reorganization.

New factoid QA experiments use [the current interface](../eval/README.md) through
[`inference.py`](../inference.py). Pretraining corpus construction is in
[triples_extraction_pipeline](../triples_extraction_pipeline/README.md); triple
quality checks are in [triple_quality_eval](../triple_quality_eval/README.md).
