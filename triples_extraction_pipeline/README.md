# Qwen3-8B triple extraction

## Environment

```bash
python3.11 -m venv .venv-extraction
source .venv-extraction/bin/activate
python -m pip install --upgrade pip
python -m pip install -r triples_extraction_pipeline/requirements.txt
python -m pip install -e .
```

Use a CUDA PyTorch build matching the installed driver. The direct extractor
uses Qwen3-8B with Transformers, disabled thinking, greedy decoding, and the
original high-recall prompt. It needs memory for an 8B model independently of
any downstream FCP model. Corpus preprocessing also uses `pysbd` for sentence
segmentation and `aiohttp` for the optional asynchronous server interface.

For vLLM, create a separate server environment with `pip install vllm`. Let vLLM
select its compatible PyTorch/CUDA stack; do not blindly combine incompatible
Torch pins. Serve the public extractor or a local snapshot and supply its
OpenAI-compatible endpoint to the batch client. The default endpoint is a
loopback example, not a deployment hostname.

## Direct extraction

The [released pretraining corpus](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B)
already contains `facts` and `text`; use it directly for training and co-occurrence
tests. The following commands extract triples for a new source corpus or new
evaluation contexts:

```bash
python -m triples_extraction_pipeline.extract \
  --dataset "$SOURCE_DATASET" --revision "$SOURCE_REVISION" \
  --split train --text-field text --output data/train.jsonl
python -m triples_extraction_pipeline.extract \
  --input data/eval_contexts.jsonl --text-field context --output data/eval_triples.jsonl
```

Output preserves source fields and adds `text` (the exact extracted passage) and
`facts` (serialized triples). A document that fails extraction stops the run;
the atomic output is not silently replaced with a partial dataset. Explicitly
split passages that exceed the model input window.

## Corpus-shard/server implementation

The original corpus implementation is retained as:

```bash
python -m triples_extraction_pipeline.prepare_triple --help
python -m triples_extraction_pipeline.text2fact_high_recall --help
```

`prepare_triple` accepts a specific gzip JSONL shard, sentence-splits long
passages, and writes both successful outputs and error records. Review error
records before assembling a final training corpus. All filesystem paths and
server endpoints are caller-controlled.
