# Internal knowledge and factual recall

Independent adaptation of [Inside-Out: Hidden Factual Knowledge in LLMs](https://arxiv.org/abs/2503.15299). The [official repository](https://github.com/zorikg/inside-out/tree/a43f110b5b22ec6fdc7c19e89afd172fd9341850) contains only a README at the checked revision; no upstream source is copied or claimed to be invoked.

Use an activated Conda evaluation environment with PyTorch, Transformers, NumPy, scikit-learn, PyArrow and threadpoolctl. Run from the repository root:

```bash
python experiments/inside_out/run.py --config config.json --stage prepare
python experiments/inside_out/run.py --config config.json --stage evaluate
python experiments/inside_out/run.py --config config.json --stage report
```

`prepare` uses original T-REx/BEAR/MyriadLAMA sources to build training. Set `training_frequency_threshold: 400` to retain only facts with document frequency strictly greater than 400; unknown counts are excluded. Set `null` to reproduce unfiltered training. This filter is applied after deduplication and ambiguity checks, before model-specific NLL selection. Original validation/test subjects remain excluded from training. Existing validation facts and >400 test/recall populations, three templates and full candidate pools stay fixed. Facts lacking a gold/incorrect pair in those unchanged pools or an unambiguous subject/relation are excluded with counts.

`evaluate` freezes each LM, uses all training facts whose first-template average-NLL Top1 is correct, and pairs gold with the lowest-NLL incorrect candidate (usually Top2). There is no equal-budget downsampling. Logistic probes use answer-tail states at every layer, C=0.01/0.1/1, and validation-only layer/C selection. Test K is the strict correct/incorrect pairwise ranking fraction, averaged across three prompts. Recall Top1 is the three-prompt mean candidate-NLL accuracy on all >400 recall rows. K does not measure an absolute number of stored facts. These are candidate-pool adaptations, not the paper's sampled-answer protocol.

Vanilla uses raw completion; FCP uses the shared empty-triple reconstruction prefix. Prefixes use the checkpoint tokenizer's native special tokens (including Gemma BOS); answers use no special tokens. No evidence or retrieval is supplied. Each model must pass actual GPU native-output, selection, probe fitting, validation, scoring and checkpoint-resume smoke before full work. Stages resume only hash-bound cached files.

Config fields:
- `out`, `seed`, `C_grid`, `candidate_batch_size`, `templates: 3`, `evaluation_threshold: 400`.
- `training_frequency_threshold: 400` (or `null` for no cutoff), `training_selection: "candidate_avg_nll_top1_correct"`, `negative_selection: "lowest_nll_incorrect_candidate"`.
- `models`: named entries with local `path`, `method` (`vanilla`/`fcp`), `hub_prefix` ending in `-8k/checkpoints/20B`, `hub_revision`, and per-file SHA256 `files`. Global `hub_revision` fixes the published snapshot.
- `data`: `source_dir` (T-REx JSONL plus BEAR/MyriadLAMA Parquet), `frequencies` JSONL, original `facts`, `candidate_pools`, reviewed `templates`, and per-dataset `recall` JSONL paths.
- `expected_evaluation_counts`: per-dataset `n_test` and `n_recall`; `files`: absolute source/data paths mapped to SHA256; `upstream`: citation and checked repository revision.

Keep submitted configs and source immutable. Outputs include `INPUTS_READY.json`, per-model smoke/pairs/probes/predictions/receipts and independently rescored `summary.json`. Optional `--model KEY` evaluates one model; `report` requires every configured model to be complete.
