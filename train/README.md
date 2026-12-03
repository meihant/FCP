# Document-restored 8k FCP training

`preprocessing.py` downloads the archived FCP source and the corresponding original FineWeb-Edu documents, reconstructs verified document intervals, splits long documents with their own triples, tokenizes, and best-fit packs to **8192 total tokens**. `train.py` trains a randomly initialized **SmolLM2-360M** with **8 GPUs**. The older `fcp.py` is a separate historical training entrypoint.

## Data and packing rules

The pinned public archive is [`meihant/AnonymousModel-mht`](https://huggingface.co/meihant/AnonymousModel-mht/tree/ae5dbe2dcc94cb47573e7ea47f2ba18e778a0faa/datasets/FCP-20B). Its readable records contain the full original 512-token source chunk and the historical FCP prompt. We extract triples from that prompt and use `original_text` for the body: the archived serialized training body may have been truncated.

Document identity and whitespace come from [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9). Source shard `i` corresponds to raw rows `[200000*i, 200000*(i+1))` in naturally sorted `data/CC-MAIN-*` parquet files. Alignment is monotonic and verifies all retained non-whitespace characters. It permits narrowly checked UTF-8 replacement-character repairs and, with exact document anchors, raw material deleted inside an archived chunk. Deleted raw material is excluded from the restored training body, and these cases are counted as `source_internal_gap_rows`. Word substitutions and unmapped source chunks stop preprocessing.

- Rejoin contiguous chunks from the same original document before splitting or packing.
- Concatenate triples in source order **without deduplication**.
- A split happens at an original chunk boundary. A fragment gets exactly the triples attached to its included source chunks. For example, if a 10k document splits after chunk 12, fragment 1 gets chunks 1–12 and their triples; fragment 2 gets chunks 13 onward and their triples. We do not infer sentence-level triple spans from text matches.
- The 8192 limit includes **prompt, triples, body, and optional `<end>`**, so a fragment's body can be shorter than 8k. No truncation or dropping overflowing triples. An indivisible source chunk that exceeds the limit is rejected.
- The literal special token `<end>` is appended only when the selected interval reaches the **verified actual original-document end**. Neither a chunk boundary nor an artificial split gets `<end>`. There is no assistant-closing `<|im_end|>` after the body; ChatML prompt delimiters remain in the prompt.
- Some archived chunks/tails are missing. We preserve the selected source corpus: missing raw text is **not silently added** with fabricated or absent triples. Disconnected intervals stay separate; a missing tail receives no `<end>`. Counts appear in `READY.json` audits. Therefore “restored” means verified retained intervals, not a claim that every archived document is complete.
- Buffer up to **1000 original document IDs**, shuffle, apply best-fit decreasing, then shuffle the resulting packs. This prevents short residual packs from all appearing at the end of the corpus. The seed is fixed at 42.
- Each document fragment has independent causal attention and reset positions inside a pack. FCP prompt labels are `-100`; loss is on body and real `<end>` tokens only.

All four baselines use the same restoration, chunk-boundary splitting, 1000-document buffer, and best-fit packing algorithm. Only the serialized input differs: plain text for Vanilla, triples plus reconstruction text for FCP, annotated text for Co-LMLM, and anonymized text for KLLM. Each representation is measured against its own 8192-token total; their split points and pack layouts can therefore differ. Every method retains the same selected source chunks and verified document ends.

## Run

Use Python 3.11 or later and a CUDA environment with compatible PyTorch, FlashAttention 2, and Liger kernels. Dependencies are listed in `requirements-doc8k.txt`. On the project cluster, new environments belong under `/cluster/work/projects/nn9851k/mht/envs/`; the scripts themselves have no cluster-path dependency.

From the repository root:

```bash
# Small real-data pilot: downloads only source shard 0 and its raw parquet prefix.
python train/preprocessing.py --output-dir /data/fcp8k --shards 0 --limit 10000

# Eight GPUs on one machine; verify a checkpoint, then resume it.
torchrun --standalone --nproc_per_node=8 train/train.py \
  --data-dir /data/fcp8k --output-dir /checkpoints/fcp8k-pilot --pilot --max-steps 1
torchrun --standalone --nproc_per_node=8 train/train.py \
  --data-dir /data/fcp8k --output-dir /checkpoints/fcp8k-pilot --pilot --max-steps 3

# Full retained 20B source corpus: downloads and processes shards 0–95.
python train/preprocessing.py --output-dir /data/fcp8k

torchrun --standalone --nproc_per_node=8 train/train.py \
  --data-dir /data/fcp8k --output-dir /checkpoints/fcp8k
```

For two four-GPU nodes, run torchrun on each node with the same `--master_addr` and `--master_port`, `--nnodes=2 --nproc_per_node=4`, and a distinct `--node_rank=0` or `1`. Total world size must be eight.

For parallel CPU preparation, first run `--stage download` once. Then assign disjoint shard IDs to workers using `--stage prepare --shards N`; after all workers succeed, run `--stage finalize` without `--shards`. Do not run multiple download jobs into the same output directory. For a deliberately selected subset, pass the same `--shards` selection to finalization. All shard indices are zero-based.

The default selected corpus has 49,131,472 archived chunks and 20,000,000,040 historical source tokens. Source-token counts use the original tokenizer per source chunk; packed training-token counts differ after restoration, prompt addition, and special tokens. The last selected source shard is cut at the original source budget, without dropping any selected chunk. The pilot finishes its current document before stopping, so `--limit` is approximate.

## Reuse the tokenized corpus across SmolLM2 sizes

The saved `tokenizer/` and packed corpus are independent of model size. The pinned native tokenizers verified for SmolLM2-135M, 360M, and 1.7B have identical SHA-256 (`9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`). Use this run's **exact expanded tokenizer**, including the special-token IDs, for every size. `READY.json` records tokenizer file hashes, and training checks them. Do not replace it with a newly downloaded native tokenizer.

To train another size, keep `--data-dir` unchanged, use a new checkpoint directory, and pass its local official `config.json`:

```bash
torchrun --standalone --nproc_per_node=8 train/train.py \
  --data-dir /data/fcp8k --output-dir /checkpoints/fcp8k-135m \
  --architecture-config /models/SmolLM2-135M/config.json
```

The same option accepts the 1.7B configuration. The trainer initializes random weights, resizes embeddings to the saved vocabulary, and retains the chosen architecture's RoPE settings. Token IDs, labels, fragment boundaries, source/triple membership and 8192-token packs are reused directly, with no tokenization or repacking. Memory and throughput for larger models require their own GPU validation. Old 512-chunk/4096-pack caches are incompatible with these document/end-marker rules and must not be substituted.

## Common hyperparameters

| Setting | Value |
|---|---|
| Model / initialization | SmolLM2-360M architecture, random weights, seed 42 |
| Context / GPUs | 8192 / 8 |
| Global batch | 128 packs = 8 GPUs × 2 packs × 8 accumulation steps |
| Learning rate | 5e-4, 2000-step linear warmup, then constant |
| AdamW | betas (0.9, 0.95), epsilon 1e-8, weight decay 0.01 |
| Gradient clipping | 1.0 |
| Parameters / optimizer moments | BF16 / BF16 |
| Attention / loss | FlashAttention 2 with explicit fragment boundaries / fused linear cross entropy |
| Recovery | Every 1000 steps and at requested stop/end; model, optimizer, scheduler, rank RNG, and exact data position |

These are the shared settings for Vanilla, FCP, Co-LMLM, and KLLM in the matched run. Co-LMLM retains its method-specific contrastive objective (weight 0.25, temperature 0.07); FCP uses reconstruction loss with a masked prompt. The shared vocabulary includes all four methods' extra tokens so embedding shapes are comparable. Native RoPE settings are retained, with maximum positions set to 8192.

Training reads each prepared pack once. An incomplete final batch is kept with globally token-normalized loss and nonempty balanced microbatches on all ranks. `--max-steps` is an absolute stop step; rerunning the command resumes automatically. Resume rejects changed data manifests, trainer code, or hyperparameters. The scripts retain the previous recovery directory for crash recovery. To start a new experiment, use a new output directory.

## Audit and tests

```bash
python -m unittest discover -s train -p 'test_*.py' -v
```

The tests cover a 10k-document split with duplicated triples, exact source membership, missing tails/gaps, genuine end markers, oversized-unit rejection, pack capacity/attention boundaries, and all eight ranks' final-batch coverage. Real-data GPU validation is separate from these CPU tests.

`documents.jsonl.gz` records original document IDs, source chunk IDs, fragment endpoints, and text/triple SHA-256 values. Each shard records packing-block offsets, source counts, audits, and a payload checksum. Finalization checks all shard checksums; training rechecks payloads before the first update. Pickle blocks are generated locally and must be treated as trusted executable input, not loaded from arbitrary third parties. Use a fresh output directory if preprocessing code changes.
