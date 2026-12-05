# Reproducibility and release record

The repository contains portable entry points derived from the working
experiment implementations. It does not include trained weights, training
corpora, Wikipedia indexes, full experimental outputs, scheduler logs, or an
original working-tree Git history.

The final FCP checkpoints and exact processed pretraining corpus are now publicly
available under the anonymous account. [fcp_resources.py](fcp_resources.py)
records all four immutable revisions, used automatically by the generation CLI
and evaluation entry points. See the [evaluation guide](archive/evaluation/README.md)
for model selection and real-checkpoint integration checks.

## Implemented invariants

- Reconstruction training masks the user prefix and optimizes assistant passage tokens.
- Triple extraction retains the high-recall instructions and final-clean-block parser.
- Co-occurrence is a normalized surface-pair document count, with configurable strict `> threshold` and default 50.
- Knowledge rank uses mean answer-token NLL and relation-local entity pools; cross-entropy is computed in FP32 even for BF16 model outputs.
- Context selection uses only mean answer NLL: vanilla-only or vanilla/FCP intersection, without context.
- Context success is strict counterfactual-over-original likelihood; ties fail.
- Calibration uses the two negative mean-NLL scores, temperature one, and 15 equal-width bins by default.
- The released human gold contains 60 documents and 1,684 majority-positive triples; all 1,951 final candidate decisions are retained.

The FP32 scoring correction can change small likelihood differences or ties
relative to the legacy BF16 cross-entropy implementation. Recompute paired
model scores with the same code version; do not mix old and new score files.

## Validation

The initial source-release run passed all 21 protocol/numerical tests with no skips,
imported the selected entry points, and completed the full FCP command on a tiny
synthetic training example through checkpoint saving. See
[validation_record.json](tests/validation_record.json). The record contains no
server names, account identifiers, or scheduler logs.

The subsequent released-resource validation passed 27 tests with no skips,
loaded all three anonymous FCP checkpoints, streamed the pinned corpus, and
checked answer NLL against masked model loss. Six evaluation CLIs were exercised
using synthetic fixtures, including one BaRDa classifier training step. See
[released_resources_validation.json](tests/released_resources_validation.json)
for pinned revisions, checks, source hashes, and limitations.

Run each evaluation's tests from its documented environment. The core protocol
suite is `python -m unittest discover -s tests -v`. Numerical likelihood tests
need PyTorch and explicitly report a skip if it is unavailable. They use tiny
synthetic weights and make no model downloads. `audit_release.py` checks syntax,
function docstrings, comment language, accidental server paths, and recognizable
credential formats. Supply additional private identity terms with `--deny-term`
locally; they are not stored in the artifact.

`tests/runtime_smoke.py` imports training and selected evaluation entry points
and performs one CPU training step with a tiny synthetic model. Install the
corresponding evaluation and extraction requirements before this aggregate check.
An import/synthetic-step check is not a reproduction of the complete experiments.

## Inputs that must be frozen for a paper-table reproduction

| Input | Current release handling |
|---|---|
| Anonymous FCP model IDs/revisions | Three final checkpoints published; immutable revisions in `fcp_resources.py` |
| Matched vanilla model IDs/revisions | Caller-supplied; not included among the three FCP checkpoints |
| Exact anonymous pretraining corpus/revision | Published as `anonymous-review-0/FCP-pretrained-20B`; the co-occurrence scanner defaults to this pinned corpus |
| Final paper/table-to-command mapping | Not supplied with the source preparation request; commands document their actual protocols |
| Training token budget, data order, batch size, seeds | Explicit training options; example defaults are not paper claims |
| Question-to-completion rewrites and model revision | Frozen rewrite input supported; regeneration requires an explicit model |
| QA evidence snapshot and filtered IDs | Explicit source/index inputs; no claim that full upstream splits equal a frozen paper subset |
| FActScore entity list, database, decoding, model revisions | Separate pipeline with caller-selected resources |
| Anonymous review URL | Must be the Anonymous GitHub mirror, not an account-identifying GitHub source URL |

The source experiments contain several QA/evidence and rewrite variants. Select
the configuration corresponding to the final manuscript before claiming exact
numerical reproduction. Benchmark downloads should be pinned by revision or
checked against the recorded source hashes.
