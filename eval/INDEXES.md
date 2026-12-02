# External full-Wikipedia indexes

Frozen retrieval inputs and their FCP/KLLM representations are included. They
reproduce the existing question-level evidence without downloading a Wikipedia
index. Use these for the standard baseline quality replay.

Co-LMLM retrieval requires the historical global fact index for the exact trained
encoder checkpoint. Its vectors cannot be shared across architectures. The
portable `FullIndex` retains approximate FAISS candidate search followed by exact
normalized-vector reranking; it does not rebuild the index or substitute contexts.

Provide a JSON manifest with paths relative to that manifest (absolute paths are
also accepted):

```json
{
  "faiss": "global.faiss",
  "dim": 960,
  "nprobe": 32,
  "candidates": 64,
  "id_stride": 1000000000,
  "checkpoint_config_sha256": "SHA256_OF_CONFIG_JSON",
  "tokenizer_sha256": "SHA256_OF_TOKENIZER_JSON",
  "weights_sha256": {"model.safetensors": "SHA256_OF_WEIGHTS"},
  "parts": {
    "0": {"database": "parts/000/colmlm20.db", "vectors": "parts/000/colmlm20.f16", "count": 123}
  }
}
```

The numbers above illustrate the schema, not a downloadable index. Use the
actual dimension, candidate count, shard counts and all shards from the original
index receipt. SQLite tables have `entries(local_id, id, value, metadata)`;
vectors are row-major float16, and IDs encode `part * id_stride + local_id`.
Model configuration, tokenizer and weight hashes must match before generation.

```bash
python eval/nq/generation.py --architecture smollm360m --method colmlm \
  --suite retrieval_evidence --checkpoint /path/to/Co-LMLM-360M-20B \
  --vendor-src /path/to/Co-LMLM/src --index-manifest /path/to/index.json \
  --out /path/to/results/retrieval/nq/colmlm
```

To regenerate Vanilla/FCP/KLLM evidence, use a Qwen3-Embedding-8B passage index
with the same layout, 4096 dimensions, 256 candidates and nprobe 32. Hashes must
identify the query encoder used to build that index:

```bash
python eval/nq/pre-processing.py --stage retrieve \
  --encoder /path/to/Qwen3-Embedding-8B --index-manifest /path/to/passage-index.json \
  --out /path/to/new-retrieval
python eval/nq/pre-processing.py --stage extract \
  --data /path/to/new-retrieval/evaluation.json --model /path/to/Qwen3-8B \
  --chunk-tokenizer /path/to/pinned-tokenizer.json --out /path/to/new-triples
python eval/nq/pre-processing.py --stage anonymize \
  --data /path/to/new-retrieval/evaluation.json --model /path/to/flair-model.pt \
  --out /path/to/new-anonymous.json
```

Retrieval encodes only the original question using the frozen search instruction,
normalizes the last-token embedding, retrieves/reranks candidates and selects
Top-3 passages. Labels and aliases are never passed to the encoder. Regeneration
preserves source order and question/completion/labels, replaces contexts, and
invalidates previous triples/maps. Use explicit `--data` paths for these new
representations. Golden-evidence Co-LMLM uses per-question context indexes and
completion-only generation (no raw context in the prompt). It does not accept
this global-index argument as a replacement.
