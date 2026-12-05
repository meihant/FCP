# Pretraining corpus

FineWeb-Edu → Qwen3-8B triples → Hugging Face `train` split with string columns `facts`, `text`. Decoding and parsing follow query-guided inference.

Run from the repository root. Store data outside the checkout.

```bash
export WORK_ROOT=/path/to/work/corpus
conda create -p /path/to/envs/fcp-corpus python=3.11 -y
conda activate /path/to/envs/fcp-corpus
pip install -r triples_extraction_pipeline/requirements.txt
pip install -e . --no-deps
export HF_HOME="$WORK_ROOT/cache"
python -m triples_extraction_pipeline.sample_fineweb --max-documents 1000 --output-dir "$WORK_ROOT/source"
```

Serve Qwen3-8B in a separate GPU environment. Set `REVISION` to its Hugging Face commit:

```bash
conda create -p /path/to/envs/fcp-server python=3.12 -y
conda activate /path/to/envs/fcp-server
pip install vllm
export REVISION=MODEL_COMMIT
vllm serve Qwen/Qwen3-8B --revision "$REVISION" --tokenizer-revision "$REVISION" --max-model-len 8192
```

In the client environment:

```bash
conda activate /path/to/envs/fcp-corpus
export REVISION=MODEL_COMMIT
python -m triples_extraction_pipeline.prepare_triple --source-dir "$WORK_ROOT/source" --output-dir "$WORK_ROOT/extracted" --model-revision "$REVISION"
python -m triples_extraction_pipeline.publish_corpus assemble --source-dir "$WORK_ROOT/source" --extraction-dir "$WORK_ROOT/extracted" --output-dir "$WORK_ROOT/release"
python -m triples_extraction_pipeline.publish_corpus validate --release-dir "$WORK_ROOT/release"
python -m triples_extraction_pipeline.publish_corpus upload --release-dir "$WORK_ROOT/release" --repo-id owner/corpus --receipt "$WORK_ROOT/upload.json"
```

Authenticate to Hugging Face before upload. Training data keeps duplicate triples.

```json
{"facts":"[Start]Marie Curie[Mid-SR]place_of_birth[Mid-RO]Warsaw[End]","text":"Marie Curie was born in Warsaw."}
```
