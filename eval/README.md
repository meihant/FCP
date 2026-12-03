# Evaluation

Open [fcp_demo.ipynb](fcp_demo.ipynb), edit `evidence`, `query` and `completion`,
then run all cells on one CUDA GPU. It uses the anonymous FCP-360M checkpoint and the shared extraction, fallback
and 32-token cached decoder. Formal 20B runs record their own checkpoint identity.
Model downloads and outputs default to `fcp-work` beside the clone.

From the repository root, with conda installed:

```bash
export FCP_WORK_DIR="${FCP_WORK_DIR:-$(pwd)/../fcp-work}"
export CONDA_PKGS_DIRS="$FCP_WORK_DIR/cache/conda"
export PIP_CACHE_DIR="$FCP_WORK_DIR/cache/pip"
export TMPDIR="$FCP_WORK_DIR/tmp"
mkdir -p "$TMPDIR"
conda create --prefix "$FCP_WORK_DIR/envs/eval" python=3.12 -y
conda activate "$FCP_WORK_DIR/envs/eval"
python -m pip install vllm accelerate jupyterlab
python -m pip install flash-attn --no-build-isolation
jupyter lab eval/fcp_demo.ipynb
```

Shared code lives directly in `eval/`: `query_guided_triple_extraction_pipeline.py`
extracts triples; `prepare_evidence.py` builds method representations;
`generation.py` runs generation; `evaluation.py` owns alias/group metrics and
scoring; `share.py` contains common runtime, prompt and checkpoint helpers.
`factoid_qa_eval/prepare_dataset.py` owns dataset preparation and release settings.
Extraction and 512-token chunking both use the Qwen3-8B tokenizer. Old FCP
representations must be rebuilt when their chunk-tokenizer hash differs.

```bash
python eval/factoid_qa_eval/prepare_dataset.py --help
python eval/generation.py --dataset nq --method fcp --architecture smollm360m --checkpoint "$FCP_WORK_DIR/model" --extractor "$FCP_WORK_DIR/Qwen3-8B" --chunk-tokenizer "$FCP_WORK_DIR/tokenizer.json" --out "$FCP_WORK_DIR/nq-fcp"
python eval/evaluation.py "$FCP_WORK_DIR/nq-fcp/predictions.jsonl"
```

Batch evaluation reads a pinned golden-evidence HF release. Full generation
requires its own GPU smoke and resume check. CPU regression checks:
`python -B -m unittest discover -s eval/tests -v`.
