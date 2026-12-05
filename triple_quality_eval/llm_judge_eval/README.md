# DeepSeek / GLM-5 fact precision and recall

This is the portable version of the recent 6,000-passage judge workflow, with
**only two metrics**. It retains the pinned judges, RAGAS 0.3.9, original
triple-to-prose rendering, raw callbacks, score reproduction and bounded retries.
`source_manifest.json` records the source-code hashes, including the November 30
precision analysis and December 2 context-recall parser repair. Original frozen
experiment directories and scores are not changed by this code reorganization.

## Metrics

| Output | RAGAS metric | Input mapping |
|---|---|---|
| `factual_precision` | `FactualCorrectness(mode="precision", atomicity="high", coverage="high")` | `response` = rendered extracted triples; `reference` = original text |
| `context_recall` | `LLMContextRecall` | `reference` = original text; `retrieved_contexts` = `[rendered triples]`; `user_input` retained |

Precision measures support for claims decomposed from the extracted response.
Recall measures support for the source sentences/units classified by the judge.
These use different decompositions; they are not a shared human-gold triple count.
The native precision implementation uses `TP / (TP + FP + 1e-8)`, rounded to two
decimals per passage. Native context recall averages binary attribution verdicts.
See the pinned upstream implementations of
[FactualCorrectness](https://github.com/explodinggradients/ragas/blob/v0.3.9/src/ragas/metrics/_factual_correctness.py)
and [LLMContextRecall](https://github.com/explodinggradients/ragas/blob/v0.3.9/src/ragas/metrics/_context_recall.py).

Fresh runs request precision mode directly. Historical precision can be
reconstructed from the forward NLI branch of the old FactualCorrectness run;
that branch was stored under `coverage`. Its old recall score is not precision
and is never relabeled. Faithfulness is not run or reported.

## Environment and judge identity

Run from the repository root. Set `ENV_ROOT` and `WORK_ROOT` to external storage
as in the [corpus guide](../../triples_extraction_pipeline/README.md):

```bash
python3.11 -m venv "$ENV_ROOT/fcp-ragas"
source "$ENV_ROOT/fcp-ragas/bin/activate"
python -m pip install -r triple_quality_eval/llm_judge_eval/requirements.txt
python -m pip install -e .
```

This is the RAGAS client environment; GPU judge serving uses its own compatible
environment. The original server used local OpenAI-compatible vLLM endpoints.
No judge weights are downloaded by the scoring client.

| Judge alias / served model name | Model repository | Pinned commit |
|---|---|---|
| `deepseek_v4_pro` | `deepseek-ai/DeepSeek-V4-Pro` | `b5968e9190ef611bbf34a7229255be88a0e937c1` |
| `glm5` | `zai-org/GLM-5-FP8` | `4f96cc5eec29dcee5d6ded54f7ffe889438f9516` |

The aliases and revisions are stored in `judges.json`. Serve the corresponding
weights at the supplied endpoint with the matching alias. The original deployment
used DeepSeek TP8/PP2 with FP8 KV cache and GLM TP16/PP1; exact serving requirements
depend on hardware/backend. Cluster-specific containers, scheduling and network
launchers are outside this portable client. Retain server deployment receipts
with the run: client-side metadata cannot attest remote weight identity.

Requests disable thinking and use an 8,192-token output limit. RAGAS's native
single-completion temperature is 0.01. Set `FCP_JUDGE_API_KEY` for an endpoint that
requires authentication; credentials are not stored in run manifests.

## Prepare identical input for both judges

For exact historical selection, use the original `sample.jsonl` with SHA-256
`853e83c15884d1b8223ffa6e4d4b4154e701a612d69856840c9f6092feb7295f`:

```bash
python -m triple_quality_eval.llm_judge_eval.prepare_sample \
  --input "$WORK_ROOT/original-sample.jsonl" \
  --input-sha256 853e83c15884d1b8223ffa6e4d4b4154e701a612d69856840c9f6092feb7295f \
  --output-dir "$WORK_ROOT/judge-input"
```

For a new selection, provide JSONL containing `facts` and `text` and omit that
historical checksum. Optional original fields include `id`, `response`,
`user_input`, `shard_id`, `shard_population`, and `shard_sample_size`.
This command freezes **all supplied rows**; it does not resample the corpus or
choose records by judge score. Both judges must use the same prepared directory.

Existing rendered responses and sampling metadata are preserved. Otherwise,
triples become `subject relation object.` lines with relation underscores replaced
by spaces. Repeated triples remain. Nonempty malformed outputs remain verbatim;
empty fields fail preparation. Historical selection excluded empty fields and
replenished within shard; reproducing it requires the frozen sample, not a new
uniform sample. Prepared bytes can differ after validation/serialization; the
manifest records both the input checksum and the prepared checksum.

## Score

After starting the respective judge servers:

```bash
python -m triple_quality_eval.llm_judge_eval.run_judges \
  --sample-dir "$WORK_ROOT/judge-input" --judge deepseek_v4_pro \
  --base-url http://127.0.0.1:18080/v1 \
  --output-dir "$WORK_ROOT/judges/deepseek_v4_pro" --concurrency 16

python -m triple_quality_eval.llm_judge_eval.run_judges \
  --sample-dir "$WORK_ROOT/judge-input" --judge glm5 \
  --base-url http://127.0.0.1:18081/v1 \
  --output-dir "$WORK_ROOT/judges/glm5" --concurrency 16
```

Each run first scores and audits one real passage before opening the worker pool.
Its identity includes the frozen input, model revision, metric settings, installed
metric source hashes and local code hashes. Resume uses the same command and
identity; changing inputs or metrics requires a new output directory.

API, parser, nonfinite-score and audit failures receive at most two archived
full-row retries. Low valid scores never trigger retries. Same-count NLI wording
changes are kept as warnings; missing/count-mismatched verdicts fail the audit.
The original high-concurrency Slurm tuning machinery is replaced by an explicit
bounded `--concurrency`; metric prompts and score formulas remain native.

Each output directory contains:

- `run_config.json`: model, input, metric and code identity.
- `rows/<id>.json`: both scores, raw prompts/responses, verdict audits and usage.
- `previous_attempts/`: failed attempts retained for accounting.
- `PREFLIGHT_PASSED.json`: successful first-passage score/audit gate.
- `summary.json`: paired valid passage means, failures and total usage.
- `COMPLETE.json` or `INCOMPLETE.json`: completeness and summary checksum.

A final result requires both metrics for every selected passage. Partial means
are descriptive. When complete original stratum metadata is supplied, the report
also gives original-shard-weighted conditional means and sampling intervals;
these intervals exclude systematic judge error. Without that metadata it reports
passage means only. The two judges are reported separately.

## Replay saved historical outputs without model calls

Use the historical per-judge directories containing both `sample.jsonl` and
`rows/`. Precision comes from the saved FactualCorrectness NLI branch; recall
comes from the later context-recall run:

```bash
python -m triple_quality_eval.llm_judge_eval.replay_saved \
  --sample "$WORK_ROOT/original-sample.jsonl" \
  --precision-dir "$WORK_ROOT/historical-triple-judge/glm5" \
  --recall-dir "$WORK_ROOT/historical-context-recall/glm5" \
  --output-dir "$WORK_ROOT/replayed/glm5"
```

Repeat with DeepSeek's directories. Both saved-run sample checksums must match
the supplied sample, and both run configurations must identify the same judge
checkpoint. The decoder uses JSON string-aware boundaries, fixing the
historical unmatched-brace-inside-string issue. It then uses RAGAS's native
classification schema, ensemble and context-recall scoring. Parser repair reads
saved outputs and makes **zero new model requests**. Source trace hashes are
saved and source files remain untouched. Missing/invalid traces remain failures.

## Validation scope

```bash
python -m unittest discover -s tests -p 'test_triple_quality_eval.py' -v
```

Offline tests exercise metric direction, precision reproduction, JSON boundaries,
renamed human imports, retry/resume and first-passage gating. They do not establish
GPU server compatibility or new DeepSeek/GLM evaluation results. Fresh precision
runs are distinct from historical scores and require real judge execution.
