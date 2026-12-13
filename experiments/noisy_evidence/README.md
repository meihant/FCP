# Noisy-evidence evaluation

Compare final 20B Vanilla/FCP SmolLM2-360M-8k checkpoints on NQ and HotpotQA. Keep golden evidence first, append ranked Wikipedia passages, then the unchanged completion. Both methods receive the same evidence before their respective processing.

Use the existing Conda evaluation environment. CPU retrieval additionally requires Pyserini and its compatible Java runtime; reranking uses Transformers and extraction uses the existing Qwen3-8B/vLLM environment. Run stages from the repository root (separate processes release GPU memory):

```bash
cp experiments/noisy_evidence/config.example.json config.json
# Set local asset/output paths and any additional input-manifest hashes.
python experiments/noisy_evidence/run.py --config config.json --stage pin
python experiments/noisy_evidence/run.py --config config.json --stage prepare
python experiments/noisy_evidence/run.py --config config.json --stage rerank
python experiments/noisy_evidence/run.py --config config.json --stage extract
python experiments/noisy_evidence/run.py --config config.json --stage cohort
python experiments/noisy_evidence/run.py --config config.json --stage evaluate
python experiments/noisy_evidence/run.py --config config.json --stage report
```

- Retrieval: original question only; full-Wikipedia BM25 Top-100 (`k1=0.9`, `b=0.4`), exact-text deduplication, then **Qwen3-Reranker-4B** with its official yes/no relevance prompt. No answer or alias participates in retrieval, ranking or extraction. The supplied Lucene index must store raw JSON `contents` containing contiguous passages of at most 100 native SmolLM tokens. Registered source: `wikimedia/wikipedia`, `20231101.en`, revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, 53,643,003 passages. Index construction is external to this experiment; pin its source/build manifests in `files`.
- Conditions: nested prefixes **K=0, 5, 10, 15, 20** of one ranked list; K=0 is golden-only. Retrieved passages are not filtered for answer overlap, so they may help as well as distract. Labels and completions stay unchanged.
- FCP: shared query-guided extraction over the entire combined evidence, shared exact triple merging and reconstruction template. Empty/invalid extraction uses the shared empty-triple template plus full raw evidence. Triple-prompt overflow likewise falls back to full raw evidence.
- Inference: zero-shot completion, BF16, greedy with KV cache, at most **32 answer tokens**, batch 32. This adapter uses the shared HF loader/decoder with an explicit **8192-token total window**, reserving 32 tokens, rather than the default 4096-window preparation. Every K and method uses the same eligible IDs; no evidence is truncated. Exclusions and lengths are saved in `COHORT.json`.
- Metric: shared number-aware normalized answer/alias containment over generated answers, **not whole-answer exact match**. Actual GPU cache/state smoke and response-completeness checks precede each cell. Repeated answer differences are diagnostic, not a rejection criterion.

`config.example.json` records the dataset release and protocol; replace placeholder paths before `pin`. All dataset/model assets must already be local. `pin` hashes source, model, tokenizer and extraction/ranking assets and refuses to repin a started output directory. Keep config/source immutable after starting. Models and large output files belong outside the checkout. `--method vanilla` or `--method fcp` selects one evaluation arm; `report` requires all 20 cells.

Outputs include pinned data receipts, candidate/ranking scores, extraction attempts, common cohorts, GPU smoke evidence, resumable predictions, `results.csv` and independently rescored `summary.json`. GPU results are produced by execution, not by publishing this code.

## Noisy FActScore biographies

`run_factscore.py` owns the biography top-k orchestration here. It reuses this
folder's evidence concatenation, hashes, artifact writer and Qwen3 reranker.
All extraction, native input construction, generation, GPU checks and FActScore
scoring delegate to `experiments/factscore/run.py` in separate processes. QA
inference and report validation both call `eval.evaluation.score_dataset_prediction`;
there is no separate noisy-evidence scoring metric.

Prepare a fresh launch directory outside the checkout with `PLAN.json`,
`configs/k{5,10,15,20}_{vanilla,fcp}.json` (standard FActScore configurations,
one model named `vanilla` or `fcp` per file, `input_mode: native`, unique output
paths), and an audited BM25 candidate manifest. The plan contains
`baseline_config`, `baseline_raw`, `baseline_files` (path-to-SHA256 map including
all baseline and candidate files), `candidate_audit`, `reranker`, and
`reranker_hashes`. The audit's `ALL_COUNTS.json` has ordered `source_id`, `query`,
`unique_candidates` and `candidate_file` records; each candidate file has
`question` and distinct `hits` with `id` and `text`. Queries are `<topic> is`.
Use all 500 official topics and the same shared-code identity as the top0 run.

```bash
python experiments/noisy_evidence/run_factscore.py --run-root /path/to/launch --stage seal
# Use the existing CPU, reranker, extraction and scorer environments respectively.
python experiments/noisy_evidence/run_factscore.py --run-root /path/to/launch --stage prepare
python experiments/noisy_evidence/run_factscore.py --run-root /path/to/launch --stage rank
python experiments/noisy_evidence/run_factscore.py --run-root /path/to/launch --stage inputs
# For each K=5,10,15,20: vanilla generate/score-smoke/score;
# FCP extract/anonymize/generate/score-smoke/score. Example:
python experiments/noisy_evidence/run_factscore.py --run-root /path/to/launch --stage score --k 5 --method vanilla
python experiments/noisy_evidence/run_factscore.py --run-root /path/to/launch --stage report
```

Golden evidence stays first, followed by nested ranked prefixes. Short nonempty
ranked lists repeat cyclically from rank 1 to reach 20; receipts record copied
positions. Zero-hit queries fail. Keep all topics and reuse validated top0 scores;
scoring still uses the original full article. Vanilla receives raw text; FCP uses
the existing ChatML/triple path and its audited fallback. Noisy evidence changes
neither the 128-token biography generation protocol nor the FActScore metric.
Submitted runtime snapshots remain immutable; this entrypoint is for fresh launches.
