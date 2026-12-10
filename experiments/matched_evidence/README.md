# Matched-evidence evaluation

Run Vanilla and FCP on the same dataset with raw evidence and cached query-guided triples. Reuses the shared model loader, decoder, cache checks, and scorer.

```bash
python experiments/matched_evidence/run.py --config config.json --stage prepare
python experiments/matched_evidence/run.py --config config.json --stage evaluate
python experiments/matched_evidence/run.py --config config.json --stage report
```

Use the existing evaluation environment. `prepare` checks the full dataset and input-bound triple cache; `evaluate` requires a GPU and also writes the report. `report` only validates and aggregates saved results.

The JSON config specifies:
- `public_runtime`: absolute path to this repository checkout.
- `dataset`, `dataset_repo`, `dataset_revision`, `expected_n`, `hub_cache`: pinned Hugging Face dataset and local cache. Dataset/model files must already be cached locally.
- `models`: local checkpoint directories keyed by `vanilla` and `fcp`.
- `triple_cache`: shared query-guided cache directory containing `triples.json`; all rows must be cached.
- `out`: a new output directory.
- `max_new_tokens`: answer budget, e.g. `32`; `batch_size` defaults to `32`, `total_window` to `4096`.
- `files`: map of pinned source/model/cache file paths to SHA256 hashes; `protocol`: experiment metadata recorded in the summary.

Vanilla removes triple markers and replaces relation underscores with spaces. FCP retains the original marker triples and reconstruction ChatML template. Empty triples stay empty; examples are never silently dropped or truncated. Scoring uses full-output, number-aware answer-alias containment, not EM. GPU repeat differences are diagnostic only.

Results: `scores/`, `predictions/`, `validation/`, and `summary.json`. Keep submitted code and configs immutable; use a new config/output directory for each experiment.
