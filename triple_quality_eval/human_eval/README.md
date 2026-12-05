# Triple quality and human verification

## Released human data

The paper's [annotation guidelines](data/README.md) describe the extraction task,
general rules, subject/object and relation conventions, and special cases.

`data/annotations/` contains the final majority decisions for **60 documents**:
1,951 candidate triples, of which 1,684 are majority-positive. Each annotation
records the triple, positive-vote count, and final label. `data/gold/` contains
only positive reference triples; `data/texts/` contains their source passages.
Annotator identities and personal filenames are not included. Original document
IDs are preserved; the set is not renumbered into a misleading new source order.

The majority rule is at least two positive votes out of three. Duplicate rows
in document 49 retain their first occurrence, as in the frozen source consensus.
`data/manifest.json` records gold-file hashes, protocol, and all 18 extractor
model identifiers across DeepSeek, Llama, Mistral, Phi, Qwen3, and Gemma families.

## Environment

Set `ENV_ROOT` and `WORK_ROOT` to external storage as in the
[corpus pipeline guide](../../triples_extraction_pipeline/README.md), and run commands from the repository root.

```bash
python3.11 -m venv "$ENV_ROOT/fcp-quality"
source "$ENV_ROOT/fcp-quality/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r triple_quality_eval/human_eval/requirements.txt
python -m pip install -e .
```

Fuzzy scoring needs NumPy and RapidFuzz and runs on CPU. Direct model extraction
uses the core Transformers/PyTorch environment. For LLM judging or batched
extraction, use a separate vLLM server environment:

```bash
python3.11 -m venv "$ENV_ROOT/fcp-judge-server"
source "$ENV_ROOT/fcp-judge-server/bin/activate"
python -m pip install -r triple_quality_eval/human_eval/requirements-serving.txt
```

vLLM chooses its own compatible PyTorch/CUDA dependencies. The judge is
`meta-llama/Llama-3.1-70B-Instruct`; appropriate model access and sufficient GPU
memory or model parallelism are required. Authenticate locally for gated models;
no credentials belong in the repository. BERTScore is an optional diagnostic in
the retained similarity library and requires `pip install bert-score`; it is
not the main fuzzy/LLM metric.

The optional `triple_quality_eval.human_eval.triple_similarity_local` CLI also uses a vLLM judge server for
`--method llm`. Configure `--judge-url`, `--served-model`, and `--llm_model`
(the matching tokenizer ID/path). It does not load the judge weights itself.

## Prepare a run and generate triples

```bash
python -m triple_quality_eval.human_eval.prepare_run --output "$WORK_ROOT/triple-quality"
python -m triple_quality_eval.human_eval.all_models_vllm_extract \
  --mode local --input_dir "$WORK_ROOT/triple-quality"/texts \
  --output_dir "$WORK_ROOT/triple-quality"/predictions --models Qwen/Qwen3-8B
```

Run the same extractor for every model listed in `data/manifest.json`, retaining
the same source passages and extraction prompt. `--models` accepts multiple
public model IDs or local snapshots. A compatible server can instead use
`--mode vllm_batch --api_url http://127.0.0.1:8000`; the requested model must be
served at that endpoint. Checkpoint architectures requiring a newer backend
should use a compatible separate serving environment.

`prepare_run --download-models --model-root "$WORK_ROOT/models"` additionally records pinned
Hub revisions and downloads all listed extractors. The retained
`extract_gold1684_missing` runner fills missing documents against a per-model
server using those revision records. It never treats missing predictions as
valid zero-score evaluations.

## Evaluate against the consensus gold

```bash
python -m triple_quality_eval.human_eval.evaluate_gold1684 \
  --run-dir "$WORK_ROOT/triple-quality" --method edit
python -m triple_quality_eval.human_eval.evaluate_gold1684 \
  --run-dir "$WORK_ROOT/triple-quality" --method llm --model-root "$WORK_ROOT/models" \
  --api-root http://127.0.0.1:8008 --judge-batch-size 256
```

The LLM command expects the judge tokenizer at
`$WORK_ROOT/models/Llama-3.1-70B-Instruct` and a served model named `llama3.1-70b-judge`.
Fuzzy scoring uses token-set similarity, stopword removal, plain concatenated
triples, and a 0.8 threshold. LLM judging uses the retained judge prompt, greedy
scores, the same 0.8 threshold, and strict response validation. Matching takes
the best match in each direction; it is not a one-to-one assignment. Report
macro hard F1 over all 60 documents. The evaluator verifies complete prediction
coverage and refuses partial model summaries.
