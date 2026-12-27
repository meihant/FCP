# Golden-evidence FActScore

FCP and Vanilla complete `<topic> is` for all 500 official topics in order, without a frequency filter. Vanilla uses the Wikipedia excerpt directly. FCP uses its cached triples. OpenFActScore retrieves evidence from the full article for verification.

## One-time setup

Follow the [container and model setup](../../eval/README.md#evaluation) first. Run these commands from the repository root.

Skip this section for QA. For FActScore gold, run all three stages once. For FActScore retrieval, stop after `assets`.

- `assets` downloads the topics, Wikipedia data and scoring models.
- `pin` records the configuration and checksums of the code and resources. `evidence` checks this record at startup.
- `evidence` prepares one gold passage for each of the 500 topics.

Set `HF_TOKEN` with access to [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it). Run setup on a networked node with Python 3 and Git. Keep `FCP_WORK_DIR` outside the checkout.

```bash
bash run.sh -m pip install -r experiments/factscore/requirements.txt
bash run.sh -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python3 experiments/factscore/setup_scorer.py --fcp-work-dir "$FCP_WORK_DIR"
export FACTSCORE_CONFIG="$FCP_WORK_DIR/configs/factscore-fcp.json"

APPTAINERENV_HF_TOKEN="${HF_TOKEN:?Set HF_TOKEN first}" \
    bash run.sh experiments/factscore/run.py --config "$FACTSCORE_CONFIG" --stage assets
bash run.sh experiments/factscore/run.py --config "$FACTSCORE_CONFIG" --stage pin
bash run.sh experiments/factscore/run.py --config "$FACTSCORE_CONFIG" --stage evidence
```

## Generate and score

Run the [FActScore gold command](../../eval/README.md#add-factscore-to-the-gold-run) on one GPU.

The shared evaluation driver samples up to 128 tokens with temperature 0.7 and top-p 0.9. It writes `score.json` for each seed (42, 43, 44) and the mean and sample variance in `summary.json`. The staged experiments below use a separate greedy protocol.

The JSON field `scoring.is_npm` controls NPM verification. It defaults to `true` in all example configs.

The five stages below default to batches of 128. NPM checks each fact that Gemma accepts. Reduce the relevant setting if GPU memory is limited. OLMo and Gemma sample, so batch size can affect scores.

| Stage | Override |
|---|---|
| Triple extraction | `--extraction-batch-size` |
| Biography generation | `--batch-size` |
| Retrieval | `FACTSCORE_RETRIEVAL_BATCH_SIZE` |
| OLMo fact generation | `FACTSCORE_AFG_BATCH_SIZE` |
| Gemma verification | `FACTSCORE_AFV_BATCH_SIZE` |

## Alternative setup for staged experiments

Skip this section if you used the FCP-360M container setup. For a custom multi-model experiment, use a Python 3.12 PyTorch and Transformers environment with `virtualenv` installed.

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

### Preparing a custom configuration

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
