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

## Layout

The release includes training, Qwen3-8B triple extraction, downstream evaluation,
and a reviewed 60-document triple-quality benchmark.

```text
train/                              FCP reconstruction training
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

## Environment for generation testing and training

Use Python 3.11. The root environment covers `generate.py`, `FCPPipeline`, and
`train.fcp`; each evaluation directory documents its own additional environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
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
12.8. A GPU is recommended for generation and required for the provided BF16
training command. CPU generation is available with `--device-map cpu`, subject
to available RAM. CUDA drivers are installed outside the Python environment.

Check the installation before downloading a large checkpoint:

```bash
python -c "import torch, transformers; print('torch', torch.__version__); print('transformers', transformers.__version__); print('CUDA available:', torch.cuda.is_available()); print('CUDA build:', torch.version.cuda)"
python generate.py --help
python -m train.fcp --help
```

Configure a local download cache if desired:

```bash
export HF_HOME="$PWD/cache/huggingface"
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

Set `FCP_MODEL` to the anonymous Hugging Face checkpoint ID provided with the
submission, or to a downloaded checkpoint directory. A real anonymous model ID
has not yet been configured in this artifact; no author-identifying fallback is
embedded.

```bash
export FCP_MODEL=/path/to/fcp-checkpoint
python generate.py --model "$FCP_MODEL" --prompt "Who wrote Nineteen Eighty-Four?"
```

For evidence-conditioned generation, put a passage in `passage.txt`:

```bash
python generate.py --model "$FCP_MODEL" \
  --prompt "Who wrote Nineteen Eighty-Four?" --context-file passage.txt
```

This loads **Qwen/Qwen3-8B** as a separate extractor. Budget its memory in addition
to the FCP model. Pre-extracted triples avoid loading an extractor:

```bash
python generate.py --model "$FCP_MODEL" \
  --prompt "Who wrote Nineteen Eighty-Four?" --triples-file triples.txt
python generate.py --model "$FCP_MODEL" --prompt "Reconstruct the passage" \
  --triples-file triples.txt --reconstruct --max-new-tokens 256
```

The triple format is one triple per line:

```text
[Start]Nineteen Eighty-Four[Mid-SR]written_by[Mid-RO]George Orwell[End]
```

Python interface:

```python
from fcp_inference import FCPPipeline

pipe = FCPPipeline.from_pretrained(
    "/path/to/fcp-checkpoint", device_map="auto", torch_dtype="auto"
)
answer = pipe(
    [{"role": "user", "content": "Who wrote Nineteen Eighty-Four?"}],
    triples="[Start]Nineteen Eighty-Four[Mid-SR]written_by[Mid-RO]George Orwell[End]",
)
print(answer)
```

Evidence-conditioned QA continues inside the reconstruction assistant turn.
`completion=""` reconstructs the passage instead. FCP reconstruction pretraining
does not imply general instruction tuning. Overlong prompts and malformed
triples raise errors; they are not silently removed.

## Extract triples and construct training data

Supply the anonymous Hugging Face corpus ID and pin its revision. The dataset
must expose the original passage as `text`. Use the exact pretraining document
set for co-occurrence measurements; substituting a broader FineWeb-Edu collection
changes those counts.

```bash
python -m triples_extraction_pipeline.extract \
  --dataset "$PRETRAIN_DATASET" --revision "$PRETRAIN_REVISION" --split train \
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

## Train FCP

Training initializes model weights **from the base architecture configuration**;
`--base_model` supplies the architecture/tokenizer, not pretrained weights. The
trainer adds the four triple markers and formats reconstruction requests using
ChatML. Only the original passage (the assistant response) contributes to the
training loss. Training streams JSONL or gzip JSONL files. Configure the
architecture and token budget to match the experiment being reproduced.

```bash
torchrun --nproc_per_node=1 -m train.fcp \
  --workdir . --data_file data/train.jsonl \
  --base_model HuggingFaceTB/SmolLM2-135M \
  --output_dir runs/fcp-135m --cutoff_len 2048 \
  --per_device_train_batch_size 8 --gradient_accumulation_steps 8 \
  --learning_rate 3e-4 --max_steps 8000 --seed 42
```

The command is a configurable example, not a claim that 8,000 steps reproduce the
paper's token budget. Streaming resume supports `--resume_from_checkpoint auto`
and `--skip_seen_samples auto`. Keep world size, batching, and dataset order fixed
when relying on automatic sample-offset inference.

## Evaluation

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

The original scorer tokenizes prefix and answer separately, adding a boundary
space when needed. It averages over answer tokens only and scores no EOS token.
If the combined sequence exceeds the context window, it left-truncates the
prefix while retaining all answer tokens. Empty answers and answers that cannot
fit with a context token are rejected.

## Validation and release status

This is an anonymous review artifact. Author-owned model and corpus identifiers
are supplied explicitly at runtime. Public benchmark and third-party model
identifiers are retained for reproducibility. No model weights are included.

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
