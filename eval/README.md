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

Choose `vanilla`, `kllm`, `co-lmlm` (index only), `co-lmlm+rag` (index and prompt), or `fcp`. Use `--show-examples` for one example per dataset after scoring. Use `--plan` to inspect inputs before generation.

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
