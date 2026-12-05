# FineWeb sample → triples → Hugging Face pretraining corpus

This directory owns the full **corpus construction** workflow: download a pinned
FineWeb sample, split documents into passages, extract factual triples, validate
all shards, and publish a Hugging Face dataset with `facts` and `text` columns.
Run the commands below from the repository root.

The historical [FCP-pretrained-20B release](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B/tree/15391edfe8e46ee60a6047b2f68d61383e618193)
contains 49,946,998 passage/triple pairs in 98 gzip JSONL shards. This workflow
creates **a new corpus in the same format**. Choosing a current FineWeb sample
does not reproduce that historical selection or its exact model outputs. To use
the original corpus, load the pinned release directly. The `20B` name is a
historical approximate budget, not a guarantee made by this downloader.

## Stages and files

```text
Pinned FineWeb-Edu sample (text, id, upstream metadata)
  sample_fineweb.py
    ↓ source/data/fineweb-00000.jsonl.gz + source/manifest.json
  prepare_triple.py + text2fact_high_recall.py
    ↓ extracted/data/train-00000.jsonl.gz
    ↓ extracted/errors/train-00000.jsonl.gz
    ↓ extracted/manifests/train-00000.json
  publish_corpus.py assemble / validate
    ↓ release/data/train-00000.jsonl.gz   {facts, text}
    ↓ release/manifest.json + release/README.md
  publish_corpus.py upload
    ↓ Hugging Face dataset, default configuration, train split
    ↓ upload receipt with immutable dataset commit
  train/preprocessing.py → tokenizer-specific training data → train/train.py
```

| File / directory | Responsibility |
|---|---|
| `sample_fineweb.py` | Download a deterministic ordered source prefix or the entire selected split |
| `prepare_triple.py` | Sentence/token chunking, shard extraction, identity and error tracking |
| `text2fact_high_recall.py` | Asynchronous vLLM and optional local model backends |
| `prompts.py` | One frozen corpus prompt shared by both backends and quality checks |
| `find_triple_block.py` | Find the final contiguous block of complete triple lines |
| `corpus_io.py` | Streaming JSONL, atomic writes, reproducible gzip, hashes and provenance |
| `publish_corpus.py` | Verify completeness, produce the public format, upload and record its commit |
| `extract.py` | Optional direct extraction of already bounded passages from JSONL or a Hub dataset |
| [`../triple_quality_eval/`](../triple_quality_eval/README.md) | Separate human and LLM-judge evaluation workflows |

## 1. Environment and storage

Use a Python 3.11 client environment and a separate vLLM server environment. Set
`ENV_ROOT` to your external environment directory and `WORK_ROOT` to external
large-artifact storage; neither should point inside this code checkout.

```bash
export ENV_ROOT=/path/to/external/envs
export WORK_ROOT=/path/to/external/fcp-corpus
export HF_HOME="$WORK_ROOT/cache/huggingface"
mkdir -p "$WORK_ROOT"

python3.11 -m venv "$ENV_ROOT/fcp-corpus-client"
source "$ENV_ROOT/fcp-corpus-client/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r triples_extraction_pipeline/requirements.txt
python -m pip install -e .
```

The pinned extraction requirements include Transformers/PyTorch, datasets,
`pysbd`, and `aiohttp`. The client does not load model weights when using vLLM.
Let vLLM install its own compatible CUDA/PyTorch dependencies in its separate
server environment. Use GPU resources appropriate for Qwen3-8B.

## 2. Get a FineWeb sample

The default source is [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu),
configuration `sample-10BT`. The upstream card also lists `sample-100BT` and
`sample-350BT`. FineWeb-Edu is the educational subset used by FCP; the more
general `HuggingFaceFW/fineweb` can be selected explicitly with `--dataset` and
an appropriate configuration, but constitutes a different source.

Start with 1,000 documents:

```bash
python -m triples_extraction_pipeline.sample_fineweb \
  --dataset HuggingFaceFW/fineweb-edu --config sample-10BT \
  --revision main --split train --max-documents 1000 \
  --documents-per-shard 200000 --output-dir "$WORK_ROOT/source"
```

`main` is resolved **once** to a commit before streaming; every read uses that
commit, which is saved in `source/manifest.json`. For a later reproduction, pass
that recorded SHA as `--revision`. Selection is the first N rows in upstream
stream order, with no extra shuffle or deduplication. `--max-documents -1` reads
the entire selected sample configuration; `sample-10BT` is not the full FineWeb
corpus. Invalid/empty source text fails the stage rather than silently skipping.

Source shards contain:

```json
{"id":"upstream-document-id","source_row":0,"text":"Original document text ..."}
```

`source_row` is the zero-based index within the selected split. Other upstream
columns are not copied. The manifest records dataset/config/split/commit,
selection limits, counts, compressed sizes, SHA-256 hashes and code identity.
A new output directory is required; an interrupted download has no completed
manifest and should be restarted in a fresh directory.

## 3. Serve a pinned extractor

Resolve a model commit in the client environment and retain the value for both
terminals:

```bash
export EXTRACTOR_MODEL=Qwen/Qwen3-8B
export EXTRACTOR_REVISION=$(python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("Qwen/Qwen3-8B").sha)')
printf '%s\n' "$EXTRACTOR_REVISION"
```

In a GPU terminal with the same `HF_HOME`, `EXTRACTOR_MODEL` and
`EXTRACTOR_REVISION`:

```bash
python3.11 -m venv "$ENV_ROOT/fcp-corpus-server"
source "$ENV_ROOT/fcp-corpus-server/bin/activate"
python -m pip install vllm
vllm serve "$EXTRACTOR_MODEL" \
  --revision "$EXTRACTOR_REVISION" --tokenizer-revision "$EXTRACTOR_REVISION" \
  --served-model-name "$EXTRACTOR_MODEL" --host 127.0.0.1 --port 8000 \
  --max-model-len 8192
```

Keep the server running. The client uses the same model's tokenizer at the same
revision. Its manifest records this **declared server identity**; an HTTP client
cannot prove which weights a remote server has loaded. Retain the server launch
command/environment with the experiment. Configure `--api-url` for a remote
server and `VLLM_API_KEY` if authentication is enabled; keys are not put in manifests.

## 4. Chunk documents and extract triples

In the client terminal:

```bash
source "$ENV_ROOT/fcp-corpus-client/bin/activate"
python -m triples_extraction_pipeline.prepare_triple \
  --source-dir "$WORK_ROOT/source" --output-dir "$WORK_ROOT/extracted" \
  --model "$EXTRACTOR_MODEL" --model-revision "$EXTRACTOR_REVISION" \
  --api-url http://127.0.0.1:8000 --batch-size 64 --max-concurrency 64 \
  --max-tokens-per-chunk 512 --max-new-tokens 2048
```

This processes every source shard. For parallel workers or a failed-shard rerun,
add `--shard-index 0` (zero-based source-manifest order). Workers may share an
output directory but must own distinct shard indices.

- Strip document boundary whitespace; split long documents at English sentence
  boundaries with `pysbd`, packing sentences within 512 Qwen3 tokens.
- Split a single overlong sentence by tokenizer tokens. Sentence packing joins
  with spaces, and token splits decode back to text: `text` is the actual
  extraction passage, not guaranteed byte-identical to the original document.
- Use the frozen corpus prompt, disabled thinking, greedy decoding
  (`temperature=0`, seed 42), and at most 2,048 generated tokens. These are corpus
  settings; current query-guided evaluation has its own decoding protocol.
- Retain the final contiguous complete triple block. Validate marker syntax,
  retain repeated triples, and preserve document/chunk order. The prompt asks
  the model to avoid duplicates; postprocessing does not deduplicate training data.
- Record HTTP errors, empty/malformed triples, and token-limit truncation as
  errors. A batch with missing or reordered responses fails immediately.

Intermediate success records retain identity for coverage checks:

```json
{"source_id":"doc-1","source_row":0,"document_index":0,"chunk_index":0,"text":"George Orwell wrote Nineteen Eighty-Four.","facts":"[Start]George Orwell[Mid-SR]wrote[Mid-RO]Nineteen Eighty-Four[End]"}
```

Each shard has an error file, even when empty, and a manifest with source hash,
model/tokenizer commit, settings, counts, code hashes and output hashes. Files
are atomically replaced; a receipt is written only after a whole shard finishes.
Any error marks that shard `failed` and makes the command exit unsuccessfully.

Inspect `extracted/errors/`, address the failure, then rerun the affected shard
with `--shard-index N --overwrite`. This replaces that shard's old results;
there is no append mode that could duplicate examples. If prompt/model/settings
change, rerun **all** shards under the new configuration: assembly rejects mixed
settings or code identities. No automatic error dropping is performed.

## 5. Assemble and validate the Hub format

```bash
python -m triples_extraction_pipeline.publish_corpus assemble \
  --source-dir "$WORK_ROOT/source" --extraction-dir "$WORK_ROOT/extracted" \
  --output-dir "$WORK_ROOT/release"
python -m triples_extraction_pipeline.publish_corpus validate \
  --release-dir "$WORK_ROOT/release"
```

Assembly requires every source shard exactly once, successful matching receipts,
zero errors, unchanged hashes, consistent settings/code, and ordered chunk
coverage. It validates every row and projects the intermediate columns to exactly:

| Column | Type | Meaning |
|---|---|---|
| `facts` | string | One or more triples, separated by newlines |
| `text` | string | The passage reconstructed by the pretraining objective |

A triple is `[Start]subject[Mid-SR]relation[Mid-RO]object[End]`. The public dataset
contains strings, not token IDs, chat messages, labels or packed sequences.

```json
{"facts":"[Start]Nineteen Eighty-Four[Mid-SR]written_by[Mid-RO]George Orwell[End]\n[Start]Nineteen Eighty-Four[Mid-SR]published_in[Mid-RO]1949[End]","text":"George Orwell wrote Nineteen Eighty-Four, published in 1949."}
```

```text
release/
  README.md                    Generated dataset card, default config/train split
  manifest.json                Source/extraction lineage, counts, sizes and hashes
  data/
    train-00000.jsonl.gz
    train-00001.jsonl.gz
    ...
```

No random sampling, filtering or deduplication occurs at publication. Repeated
records and triple lines remain. Gzip headers are deterministic. The manifest
reports measured record counts, not an inferred token budget. Source and
intermediate shards stay in external work storage; they are not uploaded.

## 6. Upload to Hugging Face and load the pinned result

Choose your destination dataset repository and authenticate with write access:

```bash
hf auth login
python -m triples_extraction_pipeline.publish_corpus upload \
  --release-dir "$WORK_ROOT/release" --repo-id YOUR_ORG/YOUR_DATASET \
  --receipt "$WORK_ROOT/upload-receipt.json"
```

Add `--private` to create a private repository. Upload revalidates the complete
release and sends only its card, manifest and listed data shards using the
[Hub upload API](https://huggingface.co/docs/huggingface_hub/guides/upload).
It refuses a destination containing unrelated `data/` files; use a fresh repo
for a different corpus. The receipt records the resulting immutable commit SHA.
For a multi-gigabyte release, keep the upload process running until it returns
that commit; a failed attempt is not a published release receipt.

```python
import json
import os
from pathlib import Path
from datasets import load_dataset

receipt = json.loads((Path(os.environ["WORK_ROOT"]) / "upload-receipt.json").read_text())
rows = load_dataset(receipt["repo_id"], revision=receipt["revision"],
                    split="train", streaming=True)
print(next(iter(rows)))  # {'facts': str, 'text': str}
```

Model weights, caches, source/error files and local paths are not part of the
public corpus. Follow source dataset/model attribution and terms when publishing.

## Training and human verification

Corpus construction ends at the readable `facts`/`text` release. See
[TRAINING.md](../TRAINING.md) for document restoration, tokenization, aligned
splitting, packing and training. FCP conditions on triples and computes loss
only on reconstructed text. The existing training recipes pin their own source
manifests; a new release needs an explicit source/provenance update in that
workflow, not just replacement of a dataset name.

[Human verification](../triple_quality_eval/human_eval/README.md) contains the
60-document benchmark, consensus gold and fuzzy/LLM scoring. It assesses
extractor quality; it is not a per-record filter for the full pretraining corpus.
Its module path is now `triple_quality_eval.human_eval`.
Historical downstream experiments are in [archive/evaluation](../archive/evaluation/README.md);
current downstream evaluation remains in [eval/](../eval/README.md).

For small, already bounded passages, the optional direct Transformers utility is:

```bash
python -m triples_extraction_pipeline.extract \
  --input "$WORK_ROOT/passages.jsonl" --output "$WORK_ROOT/direct.jsonl"
```

It retains input fields and adds `facts`/`text`; it does not create the shard
receipts required by `publish_corpus assemble`. Use the manifest-based stages
above for a complete source-to-Hub corpus build.

## Checks

```bash
python -m unittest discover -s tests -p 'test_corpus_pipeline.py' -v
python -m unittest discover -s tests -p 'test_protocols.py' -v
python audit_release.py
```

Pipeline tests use a deterministic fake tokenizer and extractor to exercise
sampling, shard extraction, failure handling, packaging and upload metadata
without downloading weights or uploading data. A real GPU extractor run and
Hub upload are separate operations, performed by the commands above.
