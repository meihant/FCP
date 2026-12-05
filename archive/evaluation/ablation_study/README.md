# 2B-token ablation training

Training code for three randomly initialized SmolLM2-1.7B variants:

| Variant | Input and loss |
|---|---|
| KLLM | Anonymized text with document-local entity type/identity tokens; standard next-token loss. |
| FCP-random-triple | Other-document triples replace the facts-token positions; loss on the original passage only. |
| FCP-random-text | Other-document text replaces the facts-token positions; loss on the original passage only. |

All three recipes use **9,756 updates with cosine decay completed at the end**,
peak LR `5e-4`, warmup ratio `0.03`, weight decay `0.1`, gradient clipping `1.0`,
seed `42`, BF16, gradient checkpointing, and input cutoff `4096`.
Eight GPUs × batch 16 × accumulation 4 = 512 records/update, or 4,995,072
records at the nominal 2B source-text budget. This budget excludes added prefix
length. The KLLM recipe is updated to this schedule; it does not reproduce the
historical intermediate checkpoint from a longer run.

## Setup

Use Python 3.11 in a separate environment from the repository's 5.x evaluation tools.

```bash
pip install -r archive/evaluation/ablation_study/requirements.txt
# Only needed for KLLM corpus preparation:
pip install -r archive/evaluation/ablation_study/requirements-ner.txt
python archive/evaluation/ablation_study/prepare_base.py --output /path/to/base-config
```

`prepare_base.py` downloads only the configuration/tokenizer of the pinned
anonymous FCP-1.7B resource. Model weights are initialized from configuration.
Use the original compressed JSONL shards of the pinned anonymous corpus in
[`fcp_resources.py`](../../../fcp_resources.py), keeping shard names and order.

## Prepare data

```bash
python archive/evaluation/ablation_study/prepare_fcp_random_text.py \
  --corpus /path/to/shards --tokenizer /path/to/base-config \
  --output /path/to/pools/text.sqlite
python archive/evaluation/ablation_study/prepare_fcp_random_triple.py \
  --text-pool /path/to/pools/text.sqlite --tokenizer /path/to/base-config \
  --output /path/to/pools/triples.sqlite
python archive/evaluation/ablation_study/prepare_kllm_anonymized_corpus.py \
  --input /path/to/shards --output-dir /path/to/kllm-shards \
  --sample-modulus 8 --sample-remainder 0 --no-amp --no-sentence-batching
```

The random-control pool samples up to 256 records from the first 2,048 rows of
each shard with a fixed seed. Donors are sampled with replacement, excluding
normalized identical target text. Replacements preserve the exact facts-token
count, target tokens, attention mask, and loss mask. Random-text uses contiguous
windows; random-triple uses real facts blocks from the same pool's articles.

KLLM retains the existing per-shard one-in-eight source selection, anonymizes
named entities with Flair OntoNotes, and removes the facts field. Repeated
surfaces share an identity within a record. Numeric/date labels are unchanged.
The selected corpus is larger than 2B; the trainer stops at 9,756 updates.
Changing the scheduler does not change this existing data-selection protocol.

## Train

```bash
export BASE_CONFIG=/path/to/base-config
export TRAIN_WORK=/path/to/work
export TRAIN_DATA=/path/to/shards
export TRAIN_OUTPUT=/path/to/models/random-text-2b
export DONOR_POOL=/path/to/pools/text.sqlite
bash archive/evaluation/ablation_study/run_training.sh random-text

export TRAIN_OUTPUT=/path/to/models/random-triple-2b
export DONOR_POOL=/path/to/pools/triples.sqlite
bash archive/evaluation/ablation_study/run_training.sh random-triple

export TRAIN_DATA=/path/to/kllm-shards
export TRAIN_OUTPUT=/path/to/models/kllm-2b
bash archive/evaluation/ablation_study/run_training.sh kllm
```

The default launcher uses eight GPUs on one node. For two nodes with four GPUs,
set `NNODES=2`, `NPROC_PER_NODE=4`, `NODE_RANK`, `RDZV_ENDPOINT`, and a shared
`RDZV_ID` on each node. All data, cache, and output paths are caller supplied.
No machine-specific paths, credentials, weights, or training data are included.

## Checks

```bash
python -m unittest discover -s archive/evaluation/ablation_study/tests -v
python archive/evaluation/ablation_study/smoke.py --work-dir /path/to/smoke
python audit_release.py
```

The smoke runs one actual training step per variant with a tiny synthetic
model on a BF16-capable GPU, without downloads. It does not run the full Flair
model or repeat 2B pretraining. `validation.json` records executed checks;
`source_manifest.json` records historical source hashes before portability,
documentation, and the requested KLLM schedule changes.
