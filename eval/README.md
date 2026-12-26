# Evaluation

Use the same offline entrypoint for all methods and datasets. Point `FCP_WORK_DIR` at the workspace containing the local releases, caches and scoring resources.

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

### Generation arguments

To run **all five QA datasets**, replace `--dataset nq` in the command above with
`--dataset nq squad triviaqa hotpotqa 2wikimultihopqa` or omit `--dataset` entirely.
Use lowercase names separated by spaces. Set `--out "$FCP_WORK_DIR/results/fcp360m/qa/gold"`
for this batch. Each dataset gets its own subdirectory.

| Argument | Accepted values and defaults |
| --- | --- |
| `--method` | Choose one of `fcp` (default), `vanilla`, `kllm`, `co-lmlm` (index only) or `co-lmlm+rag` (index and prompt). Aliases include `colmlm` and `colmlm+rag`. |
| `--architecture` | One or more distinct names separated by spaces, from `smollm135m`, `smollm360m`, `smollm17b` and `gemma1b`. Defaults to `smollm360m` unless inferred from a release path. `--architectures` is an alias. |
| `--dataset` | One or more distinct names from `nq`, `squad`, `triviaqa`, `hotpotqa`, `2wikimultihopqa` and `factscore`. The first five are the default. Include `factscore` explicitly for biographies. |
| `--evidence` | `gold` (default) uses the supplied passages. `retrieval` requires `--wiki` or `FCP_WIKI` for the Wikipedia index. |
| `--input-format` | `native` (default) uses the method's standard input. `raw` and `triples` work with `vanilla` and `fcp` only. `random-triples` requires `fcp` and the pinned `--donor-pool` file. |
| `--checkpoint` | Local checkpoint directory or `MODEL`. For multiple architectures, pass the models root containing `<Method>-<Model>-20B-8k/checkpoints/20B` for each release. |
| `--extractor` | Local model directory for extracting missing triples. `run.sh` sets `FCP_EXTRACTOR` to `$FCP_WORK_DIR/models/Qwen3-8B`. |
| `--triple-cache` | Directory for reading and saving triples. For multiple datasets, pass the parent directory. Defaults to `FCP_TRIPLE_CACHE` or `$FCP_WORK_DIR/triples/completion`. |
| `--cache-dir` | Hugging Face benchmark cache directory. Defaults to `FCP_EVAL_CACHE` or the Hugging Face cache. |
| `--allow-download` | Flag with no value. Enables benchmark downloads. Omit it for offline use (the default) or pass `--local-files-only`. Model paths must still be local. |
| `--extraction-batch-size` | Positive integer for triple extraction (default `128`). |
| `--batch-size` | Positive integer for answer generation (default `128`). |
| `--out` | Fresh results directory. Required for a custom checkpoint such as `FCP-360M`. Standard release paths support automatic output naming. |

Append `--plan` to check inputs without generating answers. Add `--show-examples`
to a generation run to print one scored example per dataset.

<details>
<summary>Additional generation options</summary>

| Argument | Accepted values and defaults |
| --- | --- |
| `--plan`, `--prepare-only`, `--retrieve-only` | Choose at most one. Inspect the plan, prepare method representations, or cache retrieved passages. Retrieval alone requires `--evidence retrieval`. |
| `--scorer` | `auto` (default), `factoid` for QA or `factscore` for biographies. Use `auto` for a mixed run. |
| `--show-examples`, `--no-show-examples` | Show or hide examples after scoring. Hidden by default. |
| `--repo-id`, `--repo-type`, `--revision`, `--prefix` | Hub repository ID, `dataset` or `model`, revision and path prefix. See the [pinned QA defaults](factoid_qa_eval/defaults.json). Offline runs require a full commit hash. |
| `--factscore-hub-file` | Hub path to a JSON list of biography topics and contexts for gold evidence. |
| `--wiki`, `--wiki-root` | Lucene index directory or collection name under the Wikipedia root (default `$FCP_WORK_DIR/wiki`). |
| `--bm25-k`, `--retrieval-top-k` | Positive candidate and passage counts (defaults `100` and `5`). Keep the passage count at or below the candidate count. `--topk` aliases `--retrieval-top-k`. |
| `--retrieval-cache` | BM25 cache directory (default `$FCP_WORK_DIR/retrieval`). |
| `--reranker`, `--rerank-batch-size` | Local reranker directory and positive batch size (default `32`). `run.sh` sets `FCP_RERANKER` to `$FCP_WORK_DIR/models/Qwen3-Reranker-4B`. |
| `--reuse-triples`, `--no-reuse-triples` | Reuse cached triples by default. Regeneration requires `--method fcp --prepare-only`. |
| `--representations` | Path to prepared representations for `native` input. Use `--triple-cache` for FCP retrieval. |
| `--ner-model`, `--anonymous-cache` | KLLM entity recognition model and directory for anonymized inputs. |
| `--vendor-src`, `--annotator-model`, `--annotation-cache` | Co-LMLM `src` directory, annotator checkpoint and annotation cache directory. |

</details>

### Evaluation protocols

- NQ, SQuAD, TriviaQA, HotpotQA and 2WikiMultiHopQA use greedy decoding with 32 new tokens and report Alias Hit.
- FActScore samples up to 128 new tokens with temperature 0.7, top-p 0.9 and seeds 42, 43, 44. Each seed has its own predictions and score. `summary.json` reports the mean percentage and sample variance in squared percentage points. Examples use seed 42.
- Gold QA uses the pinned Hugging Face release. FActScore uses `FACTSCORE_CONFIG` and the prepared Wikipedia passages, or an aligned Hub JSON list of topic/context records via `--factscore-hub-file`.
- For retrieval, add `--evidence retrieval --wiki INDEX --retrieval-top-k 5`. Supply a Lucene directory or a collection name under `--wiki-root`. BM25 retrieves 100 candidates by default. Add `--reranker PATH` for Qwen3 reranking. Use `--retrieve-only` to populate the BM25 cache with Pyserini and Java on a separate CPU node. Only retrieved passages enter the generator. FActScore verification keeps its own Wikipedia database.

## Retrieved Evidence

#### Prepare the Wikipedia index

```bash
mkdir -p "$FCP_WORK_DIR/wiki"

gdown 1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I \
    -O "$FCP_WORK_DIR/wiki/enwiki-20230401.db"
```

```bash
python eval/build_factscore_index.py \
    --db "$FCP_WORK_DIR/wiki/enwiki-20230401.db" \
    --out "$FCP_WORK_DIR/wiki/factscore" \
    --threads 8
```

#### Run FCP with retrieved evidence

``` bash
python eval/generation.py \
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
    --out "$FCP_WORK_DIR/results/fcp360m/nq/top5"
```

## Experiment presets

`eval/run_suite.sh` selects configurations for the local cluster layout. Set `FCP_WORK_DIR` before launching it. From a GPU allocation use `bash eval/run_suite.sh shell` to enter the existing inference environment. In that shell run any preset below.

```bash
bash eval/run_suite.sh factscore
bash eval/run_suite.sh retrieval
bash eval/run_suite.sh matched
bash eval/run_suite.sh compute
bash eval/run_suite.sh prefix
```

Run the `bm25` preset with `BM25_IMAGE` on a compatible CPU node before `retrieval`. Set `DATASETS` (default `nq hotpotqa factscore`), `METHODS`, `DEPTHS` or `RESULTS_DIR` as needed. Use the same datasets and index for both stages. The FactScore-only preset runs all four architectures. The other presets use SmolLM2-360M.

Matched evidence crosses Vanilla and FCP with `--input-format raw` and `triples`. Empty triples stay empty. The compute control uses `VANILLA_COMPUTE` or the local step-4969 export. The random-prefix control uses `RANDOM_FCP` and `FCP_DONOR_POOL` or the local 2B control and its pinned donor pool. It samples as many triple tokens as the raw passage contains, then retains the full passage and completion.

For the original matrix workflow, use `python -m eval.benchmark --config assets.json --out "$FCP_WORK_DIR/results"` and repeat with `--collect`.
