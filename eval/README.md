# Evaluation

Run both NQ examples from the repository root. Use the same absolute work directory throughout.
Install the container and download the models once.

```bash
export FCP_WORK_DIR=/path/to/work
bash install_container.sh
bash download_models.sh
```

## Gold evidence

Use the passages supplied with each NQ question. The first run downloads the benchmark and caches extracted triples.

```bash
bash run.sh eval/generation.py \
    --method fcp \
    --architecture smollm360m \
    --dataset nq \
    --evidence gold \
    --input-format native \
    --checkpoint "$FCP_WORK_DIR/models/FCP-360M" \
    --extractor "$FCP_WORK_DIR/models/Qwen3-8B" \
    --triple-cache "$FCP_WORK_DIR/triples/completion" \
    --cache-dir "$FCP_WORK_DIR/cache/fcp-benchmarks" \
    --allow-download \
    --extraction-batch-size 128 \
    --batch-size 128 \
    --out "$FCP_WORK_DIR/results/fcp360m/nq/gold"
```

| Argument | Values and defaults |
| --- | --- |
| `--method` | `fcp` (default), `vanilla`, `kllm`, `co-lmlm` or `co-lmlm+rag`. The setup above downloads FCP. |
| `--architecture` | `smollm135m`, `smollm360m` (default), `smollm17b` or `gemma1b`. Match the checkpoint. |
| `--dataset` | Omit this flag to run all five QA datasets. Select a subset with spaces or commas, e.g. `--dataset nq squad` or `--dataset nq,squad`. The five names are `nq`, `squad`, `triviaqa`, `hotpotqa`, and `2wikimultihopqa`. |
| `--evidence` | `gold` (default) uses benchmark passages. `retrieval` uses Wikipedia passages. |
| `--input-format` | `native` (default) uses the method's standard input. FCP and Vanilla also accept `raw` and `triples`. FCP accepts `random-triples` with `--donor-pool`. |
| `--checkpoint` | Local model directory. Use the downloaded `FCP-360M` for this example. |
| `--extractor` | Local Qwen3-8B directory for extracting missing triples. |
| `--triple-cache` | Directory for gold triples. Use the parent directory when running multiple datasets. |
| `--cache-dir` | Directory for the Hugging Face benchmark files. Reuse it for both examples. |
| `--allow-download` | Flag with no value. Allows benchmark downloads. Omit it to use local files only. |
| `--extraction-batch-size` | Positive integer for triple extraction (default `128`). |
| `--batch-size` | Positive integer for answer generation (default `128`). |
| `--out` | Fresh results directory. Batch runs create a subdirectory per dataset. |

### Add FActScore to the gold run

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

Reuse the gold NQ command with a fresh `--out`. Replace `--dataset nq` with `--dataset factscore` for FActScore alone or `--dataset nq squad triviaqa hotpotqa 2wikimultihopqa factscore` for all six datasets. In a new shell, export `FACTSCORE_CONFIG` again. [Scoring details](../experiments/factscore/README.md)

## Retrieved evidence

BM25 retrieves 100 Wikipedia passages per question. Qwen3-Reranker-4B selects the top five.

**Optional CPU setup.** With `--allow-download`, the NQ command below downloads the database (about 21 GiB) and builds the index if missing. To prepare them in advance, run these commands once. Skip the download if FActScore already prepared the database.

```bash
mkdir -p "$FCP_WORK_DIR/wiki"
bash run.sh -m gdown --continue 1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I \
    -O "$FCP_WORK_DIR/wiki/enwiki-20230401.db"

bash run.sh eval/build_factscore_index.py \
    --db "$FCP_WORK_DIR/wiki/enwiki-20230401.db" \
    --out "$FCP_WORK_DIR/wiki/factscore" \
    --threads 8
```

**Run NQ with retrieved evidence**

For offline runs, cache the QA data first using the gold command with `--plan`, then omit `--allow-download` below.

```bash
bash run.sh eval/generation.py \
    --method fcp \
    --architecture smollm360m \
    --dataset nq \
    --evidence retrieval \
    --wiki "$FCP_WORK_DIR/wiki/factscore/index" \
    --bm25-k 100 \
    --retrieval-top-k 5 \
    --checkpoint "$FCP_WORK_DIR/models/FCP-360M" \
    --extractor "$FCP_WORK_DIR/models/Qwen3-8B" \
    --reranker "$FCP_WORK_DIR/models/Qwen3-Reranker-4B" \
    --triple-cache "$FCP_WORK_DIR/triples/retrieval/top5" \
    --cache-dir "$FCP_WORK_DIR/cache/fcp-benchmarks" \
    --allow-download \
    --out "$FCP_WORK_DIR/results/fcp360m/nq/top5"
```

| Argument | Values and defaults |
| --- | --- |
| `--method`, `--architecture`, `--dataset` | Same choices as [gold evidence](#gold-evidence). The example runs FCP-360M on NQ. |
| `--evidence` | Use `retrieval` to replace gold passages with retrieved text. |
| `--wiki` | Use the path shown above for automatic setup, or supply an existing Lucene index with stored passage text. |
| `--bm25-k` | Positive number of BM25 candidates per question (default `100`). |
| `--retrieval-top-k` | Number of passages to keep (default `5`). Choose an integer from `1` through `--bm25-k`. |
| `--checkpoint`, `--extractor` | Same local generator and extractor directories as in the gold example. |
| `--reranker` | Local Qwen3 reranker directory. `run.sh` defaults to the downloaded `Qwen3-Reranker-4B`. |
| `--triple-cache` | Keep retrieved triples separate from gold triples. Use a distinct directory for each retrieval depth. |
| `--cache-dir` | Reuse the benchmark cache from the gold example. |
| `--allow-download` | Enables benchmark downloads and first-time setup of the default Wikipedia index. Omit it when both are available offline. |
| `--out` | Fresh results directory for this retrieval depth. |
