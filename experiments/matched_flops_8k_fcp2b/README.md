# 360M 8k matched training FLOPs

Anchor: FCP at 2B source tokens (step4555). Audit actual packed fragments with
`audit_flops.py`; see `COUNTING_POLICY.md` for the algorithmic matrix-FLOP convention.
Include all positions in the dense output head; exclude logging-only forwards.

FCP target:18285297382480728960 FLOPs. Vanilla4B step3908:
14384775482028723840 FLOPs. Nearest Vanilla step4969:
18285789376318846080 FLOPs (+0.00269065%). Continue1061 updates.
Explicit weight-only warm start resets Adam moments, retains the original data
cursor and post-warmup constant learning rate. Do not import a later optimizer.

Use existing Conda/container environments. A pinned local plan records runtime,
model hashes, audit, environments, public source hashes and evaluation assets.
`run.sh PLAN.json` submits one4GPU training job, followed by independent afterok
jobs for NQ+HotpotQA and FActScore. Submission receipts prevent duplicates.
Actual four-rank1+2 update save/resume smoke precedes training. Save/reload after16
formal updates, then verify exact final counters and finite model weights.

Only the exported matched Vanilla is evaluated. QA uses root `inference.py`,
full NQ/HotpotQA, oracle passage plus completion, zero-shot,32-token answers and
public GPU smoke/scoring. FActScore uses `experiments/factscore/run.py`, existing
golden evidence, all500 topics,128-token greedy generation, AFG/AFV/NPM scoring,
and both GPU gates. Models, corpora, plans and results stay outside the checkout.
