# Parametric knowledge probing

## Environment

From the repository root, create a dedicated Python 3.11 environment:

```bash
python3.11 -m venv .venv-parametric_knowledge_probing
source .venv-parametric_knowledge_probing/bin/activate
python -m pip install --upgrade pip
python -m pip install -r archive/evaluation/parametric_knowledge_probing/requirements.txt
python -m pip install -e .
```

Model scoring/training uses PyTorch 2.9.1 and Transformers 5.6.0.
Use a compatible CUDA PyTorch build for GPU runs. Download-only preparation and
score postprocessing can run on CPU. Dependencies specific to this evaluation
are listed in its `requirements.txt`.

## Protocol and commands

Select a released model and the exact processed pretraining corpus:

```bash
export FCP_MODEL=anonymous-review-0/FCP-135M
export PRETRAIN_DATASET=anonymous-review-0/FCP-pretrained-20B
export PRETRAIN_REVISION=15391edfe8e46ee60a6047b2f68d61383e618193
```

Use `FCP-360M` or `FCP-1.7B` for the other scales. Model revisions are pinned
automatically; see [released resources](../README.md). The scanner also defaults
to this pinned corpus when `--dataset` and `--revision` are omitted.

Prepare original benchmark facts before scanning the pretraining corpus:

```bash
python -m archive.evaluation.download --source lama --output-dir data/lama --extract
python -m archive.evaluation.download --source lama-relations --output-dir data/lama
python -m archive.evaluation.parametric_knowledge_probing.prepare --dataset trex \
  --input data/lama/TREx --relations data/lama/relations.jsonl --output data/trex.facts.jsonl
python -m archive.evaluation.parametric_knowledge_probing.prepare --dataset bear --output data/bear.facts.jsonl
python -m archive.evaluation.parametric_knowledge_probing.prepare --dataset myriadlama --output data/myriad.facts.jsonl
```

The archive may contain a leading `data/` directory; point `--input` to its actual
`TREx` directory. T-REx keeps facts with tail-mask evidence and uses the official
relation completion template. BEAR uses the first deterministically ordered
answer-final template per fact. MyriadLAMA requires a single object and URI and
an answer-final template. Source facts are deduplicated before counting.

```bash
python -m archive.evaluation.parametric_knowledge_probing.cooccurrence \
  --facts data/trex.facts.jsonl --dataset "$PRETRAIN_DATASET" \
  --revision "$PRETRAIN_REVISION" --split train --threshold 50 --output data/trex.gold.jsonl
```

Repeat for the other benchmarks. Counts are document counts, not mention counts:
subject and object must both occur as normalized whole-token surface forms in the
same original `text` document. Normalization casefolds and collapses punctuation.
No alias expansion is used. The default cutoff is **strictly greater than 50**.
`--threshold` changes it. The scan streams the released Hugging Face pretraining
dataset. A replacement dataset must contain the exact pretraining document set.

The scan saves all counts to `OUTPUT.counts.jsonl`. Refilter without rescanning:

```bash
python -m archive.evaluation.parametric_knowledge_probing.cooccurrence \
  --facts data/trex.gold.jsonl.counts.jsonl --counts-only-input \
  --threshold 100 --output data/trex.gt100.jsonl
```

Candidates are all distinct retained objects from the **same relation and same
dataset**. Gold is always in the pool. There is no cross-relation negative pool
or minimum-pool-size filter in this entry point.

```bash
python -m archive.evaluation.parametric_knowledge_probing.rank \
  --input data/trex.gold.jsonl --model "$FCP_MODEL" --representation fcp \
  --output runs/trex.fcp.jsonl
```

For vanilla, change the model and use `--representation vanilla`. The rank score
is mean answer-token NLL (lower is better), computed with FP32 cross-entropy,
not total sequence NLL. FCP receives
the empty-facts reconstruction prefix; it is not given the tested fact. Rank ties
use stable candidate order, matching the original rank implementation, and are
also reported explicitly. Context-faithfulness ties follow its separate strict
binary rule.

FActScore has a separate [directory and workflow](factscore/README.md).
