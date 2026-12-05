# Multi-hop reasoning

## Environment

```bash
python3.11 -m venv .venv-reasoning
source .venv-reasoning/bin/activate
python -m pip install --upgrade pip
python -m pip install -r archive/evaluation/multi_hop_reasoning/requirements.txt
python -m pip install -e .
```

Run these commands from the repository root. Reader fine-tuning and BaRDa
classification use a BF16-capable CUDA GPU. Data conversion and rescoring use
CPU only. PyTorch/Transformers/Datasets versions follow this directory's
requirements file. PEFT is only used when `classification --lora` is selected.

## HotpotQA

Select a released pretraining checkpoint for the reader/classifier commands:

```bash
export FCP_MODEL=anonymous-review-0/FCP-135M
```

`FCP-360M` and `FCP-1.7B` are also supported. Model and tokenizer revisions are
pinned automatically; use `--revision` for an override. See
[released resources](../README.md). The new task-specific classification head
must be trained; it is not present in the pretrained causal-LM checkpoint.

```bash
python -m archive.evaluation.multi_hop_reasoning.prepare --dataset hotpotqa --split train --output-dir data/reasoning
python -m archive.evaluation.multi_hop_reasoning.prepare --dataset hotpotqa --split validation --output-dir data/reasoning
```

The converter keeps complete supporting paragraphs and validates every cited
sentence index. Supply `--ids` with the frozen paper subset (one ID per line) and
`--revision` with the upstream revision for exact-subset reproduction. Omitting
`--ids` intentionally prepares the full upstream split, which can differ from
historical KILT-selected subsets.

## 2WikiMultiHopQA

Obtain the official archive from the
[dataset repository](https://github.com/Alab-NII/2wikimultihop), place it at
`data/2wiki/raw/2wiki.zip`, and run:

```bash
python -m archive.evaluation.multi_hop_reasoning.prepare_2wiki --root data/2wiki
```

The converter uses official supporting sentences, answer aliases, and train/dev
splits. It records invalid-evidence exclusions, source/data hashes, and verifies
that train and validation IDs are disjoint.

For either QA dataset, use the reader training and generation commands documented
in [factoid QA](../factoid_qa/README.md), then compute the reasoning metric:

```bash
python -m archive.evaluation.multi_hop_reasoning.score \
  --predictions runs/hotpotqa/predictions.jsonl \
  --references data/reasoning/hotpotqa_validation.jsonl --output runs/hotpotqa/metrics.json
```

Report F1. The scorer applies the official `yes`/`no`/`noanswer` mismatch rule
before maximizing token F1 over reference answers.

## BaRDa

```bash
python -m archive.evaluation.multi_hop_reasoning.prepare --dataset barda --output-dir data/reasoning
python -m archive.evaluation.multi_hop_reasoning.classification \
  --model "$FCP_MODEL" --train data/reasoning/barda_train.jsonl \
  --test data/reasoning/barda_test.jsonl --mode fcp_raw \
  --output runs/barda-fcp --epochs 3 --seed 42
```

Use `--mode baseline` for vanilla. BaRDa uses a deterministic SHA-256 ID-based
80/20 split, **not an official held-out split**. Report accuracy. The retained
classification code also exposes the original empty-facts prefix condition as
`--mode ours`; it differs from inserting raw premises into the facts slot.
