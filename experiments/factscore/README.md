# Golden-evidence FActScore

FCP and Vanilla complete `<topic> is` for all 500 official topics in order, without a frequency filter. Vanilla uses the Wikipedia excerpt directly. FCP uses its cached triples. OpenFActScore retrieves evidence from the full article for verification.

## Generate and score

On one GPU, set `FACTSCORE_CONFIG` to the prepared JSON file. For FCP, also set `FCP_TRIPLE_CACHE` to the cache root.

```bash
python eval/generation.py --method fcp --dataset factscore \
    --checkpoint "$FCP_WORK_DIR/models" --architecture smollm360m \
    --max-new-tokens 128 --repetition-penalty 1.1
```

Switch to `--method vanilla` for raw evidence. FCP is the default. A full standard checkpoint path also selects the architecture. Read `factscore_percent` in `score.json` under the printed output directory. Use `--out` to override the generated path.

For multiple architectures, pass `--checkpoint "$FCP_WORK_DIR/models"` and edit `CONFIG["architectures"]` or pass `--architecture smollm135m smollm360m smollm17b gemma1b`. Each score is saved under `<out>/<architecture>/factscore/score.json`. Set `show_examples=True` or pass `--show-examples` for three examples per dataset after the summary.

The JSON field `scoring.is_npm` controls NPM verification. It defaults to `true` in all example configs.

The five stages below default to batches of 128. NPM checks each fact that Gemma accepts. Reduce the relevant setting if GPU memory is limited. OLMo and Gemma sample, so batch size can affect scores.

| Stage | Override |
|---|---|
| Triple extraction | `--extraction-batch-size` |
| Biography generation | `--batch-size` |
| Retrieval | `FACTSCORE_RETRIEVAL_BATCH_SIZE` |
| OLMo fact generation | `FACTSCORE_AFG_BATCH_SIZE` |
| Gemma verification | `FACTSCORE_AFV_BATCH_SIZE` |

## One-time setup

Use the [Conda inference environment](../../README.md#inference) for both stages. If using a Python 3.12 vLLM image instead, set `FCP_WORK_DIR` to a writable mounted directory and run inside Apptainer with `virtualenv` installed.

```bash
python3 -m virtualenv --system-site-packages "$FCP_WORK_DIR/envs/fcp_inference_py312"
source "$FCP_WORK_DIR/envs/fcp_inference_py312/bin/activate"
python -m pip install -r experiments/factscore/requirements.txt
```

In either environment, download missing language resources once before going offline.

```bash
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt punkt_tab
```

## Preparing data from scratch

Run `python experiments/factscore/setup_scorer.py --directory /path/to/OpenFActScore` once. Copy [config.example.json](config.example.json), fill in absolute paths, and point `FACTSCORE_CONFIG` to the copy. Gemma requires authorized access.

```bash
python experiments/factscore/run.py --config "$FACTSCORE_CONFIG" --stage assets
```

Repeat with `--stage pin` and `--stage evidence`. Fill the offline cache with `python eval/generation.py --dataset factscore --prepare-only --extractor "$FCP_EXTRACTOR"`.

## Reproducing staged experiments

- `run.py` uses `--config` and `--stage`. After `assets` and `pin`, run `evidence`, `extract` and `anonymize`. With a prepared input directory, use `import-inputs` for those three stages. Keep the pinned code, config and assets fixed.
- Run `generate`, `score-smoke` and `score` with `--model` for each arm, then `report`. The staged protocol uses greedy BF16 generation, batch 128, seed 42 and the same 128-token limit and 1.1 penalty. The scoring smoke uses gold text in a separate cache. Read `SUMMARY.json` and `scores.csv`. A null score means no scored response.
- All arms share the leading article text, capped at 3,072 tokens under every comparison tokenizer. List all tokenizers in `evidence_tokenizers`. Vanilla uses raw evidence, FCP uses triples with raw fallback, KLLM uses Flair anonymization and Co-LMLM uses a per-topic index. Set `retrieval_only` for Co-LMLM without RAG.
- [Matched arms](config.matched.example.json) use `query_guided` extraction once for Vanilla and FCP with raw or triple inputs. For prepared raw evidence use `import-inputs`, then `extract` and `anonymize`. Vanilla removes triple markers. FCP retains its reconstruction template. Empty triples stay empty and overflow fails.
- [Random triples](config.random.example.json) compare native FCP with random ChatML triples plus raw evidence. Supply a trusted `donors.pkl` of document IDs and triple token IDs. Sampling with replacement uses seed 42 and clips the last triple to match the raw evidence token count.
- [OpenFActScore](scorer.lock.json) uses OLMo for atomic facts, Gemma and NPM for verification, gamma 10 and generic abstention. The runner manages TorchDynamo separately for extraction and scoring.
