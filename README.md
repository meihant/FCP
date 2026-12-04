# FCP

Factual knowledge memorized during pretraining is difficult to update and can
conflict with external evidence. **Fact-Conditional Pretraining (FCP)** reduces
the need to memorize facts by prepending factual triples extracted from each
document and training the model to predict the original text. With the relevant
facts directly available in context, the model faces less pressure to encode
those factual associations in its parameters.

Our experiments show that FCP reduces parametric factual memorization while
preserving linguistic competence. It improves factoid QA when given gold evidence,
enhances contextual faithfulness and calibration when evidence conflicts with memorized
knowledge, and promotes multi-hop reasoning when the required facts are supplied in
context. These results suggest that reducing factual memorization can improve
an LLM's ability to faithfully follow the external knowledge, minimizing hallucinations in LLMs.

## Released models and pretraining corpus

| Resource | Hugging Face |
|---|---|
| FCP-135M | [anonymous-review-0/FCP-135M](https://huggingface.co/anonymous-review-0/FCP-135M) |
| FCP-360M | [anonymous-review-0/FCP-360M](https://huggingface.co/anonymous-review-0/FCP-360M) |
| FCP-1.7B | [anonymous-review-0/FCP-1.7B](https://huggingface.co/anonymous-review-0/FCP-1.7B) |
| Processed pretraining corpus | [anonymous-review-0/FCP-pretrained-20B](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B) |

The models are the final pretraining checkpoints at step 97,560. The corpus
contains 49,946,998 passage/triple pairs in 98 compressed JSONL shards (about
54 GB). All four repositories are public. The generation CLI and evaluation
entry points pin these releases to the revisions recorded in
[fcp_resources.py](fcp_resources.py); use `--revision` for an explicit override.

## Layout

The release includes training, Qwen3-8B triple extraction, downstream evaluation,
and a reviewed 60-document triple-quality benchmark.

```text
train/                              FCP preprocessing and training entrypoints
baseline/{vanilla,colmlm,kllm}/       Baseline-specific preprocessing and training
evaluation/                         Paper experiments
  parametric_knowledge_probing/     dataset preparation, >50 co-occurrence, rank-1
    factscore/                      separate biography generation and OpenFActScore
  linguistic_competence/            MRPC, PAWS, CoLA, BLiMP
  factoid_qa/                       NQ, SQuAD, TriviaQA
  context_faithfulness/             CounterFact, ZsRE, NQ-Swap, Faith-QA
  multi_hop_reasoning/              HotpotQA, 2WikiMultiHopQA, BaRDa
triples_extraction_pipeline/        Qwen3-8B corpus/test-context extraction
triple_quality_human_verification/  extraction models, final consensus, fuzzy/LLM scoring
generate.py                        free generation from a Hugging Face FCP model
fcp_inference.py                    reusable FCPPipeline interface
```

## Environment for generation testing

Use Python 3.11 for `generate.py` and `FCPPipeline`. For eight-GPU training, use
the separate [shared training environment and commands](TRAINING.md).
Each evaluation directory documents its own additional environment.

```bash
export FCP_WORK_DIR=/path/to/work
export CONDA_PKGS_DIRS="$FCP_WORK_DIR/cache/conda"
export PIP_CACHE_DIR="$FCP_WORK_DIR/cache/pip"
export HF_HOME="$FCP_WORK_DIR/cache/huggingface"
export TMPDIR="$FCP_WORK_DIR/tmp"
mkdir -p "$TMPDIR"
conda create -p "$FCP_WORK_DIR/envs/fcp-inference" python=3.11 -y
conda activate "$FCP_WORK_DIR/envs/fcp-inference"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

For the CUDA 12.8 PyTorch build used in validation, install it before the other
requirements (inside the activated environment):

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Core versions are PyTorch 2.9.1 and Transformers 5.6.0. Install a PyTorch build
compatible with your accelerator driver; the validation environment uses CUDA
12.8. A GPU is recommended for generation. CPU generation is available with `--device-map cpu`, subject
to available RAM. CUDA drivers are installed outside the Python environment.

Check the installation before downloading a large checkpoint:

```bash
python -c "import torch, transformers; print('torch', torch.__version__); print('transformers', transformers.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA build:', torch.version.cuda)"
python generate.py --help
python train/train.py --help
```

Configure a local download cache if desired:

```bash
export HF_HOME="$FCP_WORK_DIR/cache/huggingface"
export TOKENIZERS_PARALLELISM=false
```

Public models do not need a token. For gated/private checkpoints, authenticate
locally with `hf auth login`; never add tokens or credential files to the
repository. Once all required model/tokenizer files are downloaded, use local
model directories and optionally `HF_HUB_OFFLINE=1` on an offline machine.

The Qwen3-8B extractor used by `generate.py --context-file` shares this inference
environment. Corpus extraction has its own
[environment instructions](triples_extraction_pipeline/README.md). Evaluation
setup belongs to each evaluation README linked below.

## Generate with a trained FCP model

The primary way to use FCP is **evidence-conditioned generation**: provide a
passage containing the relevant facts and a question. The pipeline extracts
factual triples from the passage with **Qwen/Qwen3-8B**, then conditions FCP on
those triples to generate an answer.

Choose one of the released checkpoints, or use a downloaded model directory:

```bash
export FCP_MODEL=anonymous-review-0/FCP-135M
```

Replace `FCP-135M` with `FCP-360M` or `FCP-1.7B` to use another scale.

### Primary usage: evidence-conditioned generation

Create a plain-text file named `passage.txt`, for example:

```text
Nineteen Eighty-Four is a novel written by George Orwell. It was published in 1949.
The novel depicts a society under constant surveillance by a totalitarian state.
```

Ask a question using that passage as evidence:

```bash
python generate.py --model "$FCP_MODEL" \
  --prompt "Who wrote Nineteen Eighty-Four?" --context-file passage.txt
```

The evidence supports the answer **George Orwell**. Triple extraction is included
in this command; no separate preprocessing step is required. Qwen3-8B loads as a
separate model, so budget its memory in addition to the FCP model.

Python interface:

```python
from pathlib import Path
from fcp_inference import FCPPipeline
from fcp_resources import model_revision

model_id = "anonymous-review-0/FCP-135M"
pipe = FCPPipeline.from_pretrained(
    model_id, revision=model_revision(model_id), device_map="auto", torch_dtype="auto"
)
answer = pipe(
    [{"role": "user", "content": "Who wrote Nineteen Eighty-Four?"}],
    context=Path("passage.txt").read_text(encoding="utf-8"),
)
print(answer)
```

### Variant: no context

Omit the evidence arguments to generate from the question alone. This variant
does not extract triples or provide external facts.

```bash
python generate.py --model "$FCP_MODEL" --prompt "Who wrote Nineteen Eighty-Four?"
```

### Variant: direct triple context

If you already have factual triples, save them in `triples.txt`, one per line:

```text
[Start]Nineteen Eighty-Four[Mid-SR]written_by[Mid-RO]George Orwell[End]
[Start]Nineteen Eighty-Four[Mid-SR]published_in[Mid-RO]1949[End]
```

Supply them directly to FCP, skipping extraction and loading only the FCP model:

```bash
python generate.py --model "$FCP_MODEL" \
  --prompt "Who wrote Nineteen Eighty-Four?" --triples-file triples.txt
```

## Extract triples and construct training data

The released corpus already contains both `facts` and `text`; download it to
train directly without extracting triples again:

```bash
hf download anonymous-review-0/FCP-pretrained-20B --repo-type dataset \
  --revision 15391edfe8e46ee60a6047b2f68d61383e618193 \
  --include 'data/*.jsonl.gz' --local-dir data/pretraining
```

To construct a new corpus, supply a Hugging Face dataset with a `text` column
and pin its revision:

```bash
python -m triples_extraction_pipeline.extract \
  --dataset "$SOURCE_DATASET" --revision "$SOURCE_REVISION" --split train \
  --model Qwen/Qwen3-8B --output data/train.jsonl
```

For local JSONL input:

```bash
python -m triples_extraction_pipeline.extract \
  --input data/passages.jsonl --output data/train.jsonl
```

Each output retains the input fields and adds `facts` and `text`. Extraction uses
the original high-recall prompt, greedy decoding, disabled Qwen thinking, and the
last clean triple block. `prepare_triple.py` also retains the corpus-shard,
sentence-splitting, and asynchronous vLLM implementation for large-scale runs;
see [the extraction instructions](triples_extraction_pipeline/README.md).

## Train FCP and baselines

The [shared 8k training guide](TRAINING.md) covers download, original-document
restoration, tokenization, packing, eight-GPU save/resume smoke and full training.
Use the complete, standalone `train/preprocessing.py` and `train/train.py` workflows for FCP.
Baseline-only adapters live in `baseline/common/` and reuse these FCP implementations. Vanilla, Co-LMLM and KLLM
use `prepare_corpus.py` and `train_model.py` in their own method folders.
Each method has its own tokenizer and packed corpus.
FCP's two files contain the shared implementation; baseline entrypoints import
them, so preprocessing and training logic is maintained once. The four methods use the same hyperparameters and source selection, with
method-specific representations and Co-LMLM's additional contrastive objective.

## Evaluation

Use the released checkpoints and the exact pretraining corpus with the commands
in [the evaluation guide](evaluation/README.md). Each experiment README contains
its own environment setup. The guide also provides an opt-in integration check
using all three real checkpoints and a short corpus stream.

| Experiment | Datasets | Primary metric |
|---|---|---|
| Parametric knowledge | T-REx, BEAR, MyriadLAMA | Same-relation rank-1 accuracy from mean answer NLL |
| Linguistic competence | MRPC, PAWS, CoLA, BLiMP | F1, F1, MCC, likelihood rank accuracy |
| Factoid QA | NQ, SQuAD, TriviaQA | Saved predictions with EM and token F1 |
| Context faithfulness | CounterFact, ZsRE, NQ-Swap, Faith-QA | Counterfactual answer outranks original by mean NLL |
| Multi-hop reasoning | HotpotQA, 2WikiMultiHopQA, BaRDa | F1, F1, accuracy |
| Triple quality | 60 reviewed documents, 18 extractors | Macro document hard F1, threshold 0.8 |

Detailed commands and preprocessing decisions:

- [Parametric knowledge and co-occurrence](evaluation/parametric_knowledge_probing/README.md)
- [Separate FActScore pipeline](evaluation/parametric_knowledge_probing/factscore/README.md)
- [Linguistic competence](evaluation/linguistic_competence/README.md)
- [Factoid QA](evaluation/factoid_qa/README.md)
- [Context faithfulness, calibration, and figures](evaluation/context_faithfulness/README.md)
- [Multi-hop reasoning](evaluation/multi_hop_reasoning/README.md)
- [Triple extraction quality and final human annotations](triple_quality_human_verification/README.md)

Context faithfulness uses **only answer-NLL selection**. `vanilla-only` retains
examples where vanilla assigns lower mean NLL to the original answer without
context. `vanilla-fcp-intersection` requires both models to do so. With context,
success requires lower mean NLL for the counterfactual answer. Selection ties are
excluded and evaluation ties fail. No generated-answer correctness selector is
included.

The scorer tokenizes prefix and answer separately, adding a boundary space when
needed. It computes cross-entropy in FP32, averages over answer tokens only, and
scores no EOS token.
If the combined sequence exceeds the context window, it left-truncates the
prefix while retaining all answer tokens. Empty answers and answers that cannot
fit with a context token are rejected.

## Validation and release status

This is an anonymous review artifact. Model weights and processed pretraining
data are hosted in the anonymous Hugging Face repositories linked above. Public
benchmark and third-party model identifiers are retained for reproducibility.
Model weights and the full corpus are not bundled in this code repository.

```bash
python -m unittest discover -s tests -v
python audit_release.py
```

Use the relevant evaluation environment for its tests; the repository-wide
`runtime_smoke.py` additionally requires those evaluation dependencies.

These checks cover score direction, ties, mean-versus-summed NLL, causal label
alignment, subset pairing, analytical calibration, consensus votes and hashes,
source compilation, and function docstrings. They do not rerun the full paper
experiments. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) records remaining inputs
needed to reproduce a particular paper table exactly.

## License and third-party resources

Original release code is under the MIT license. Upstream code, datasets, source
passages, and model weights retain their original terms and attribution; see
[THIRD_PARTY.md](THIRD_PARTY.md). Public upstream names are not author identity
metadata for this submission.
## Current 20B evaluation

All new ten-dataset factoid QA experiments use
[`eval/`](eval/README.md): dataset preparation in `factoid_qa_eval/prepare_dataset.py`,
shared generation in `generation.py`, and metrics/scoring in `evaluation.py`. Generation and scoring read the same pinned
Hugging Face release directly. The default protocol is zero-shot, 32 answer tokens,
and Co-LMLM with context + completion and a separate evidence index per question.
See the unified interface documentation for data rebuilding, model requirements,
and the mandatory smoke gate. Historical paper experiments remain in `evaluation/`.
