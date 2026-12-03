# Document-restored 8k training

Canonical entrypoints (each folder contains only these two Python files):

| Method | Preprocessing | Training |
|---|---|---|
| FCP | `train/preprocessing.py` | `train/train.py` |
| Vanilla | `baseline/vanilla/preprocessing.py` | `baseline/vanilla/train.py` |
| Co-LMLM | `baseline/colmlm/preprocessing.py` | `baseline/colmlm/train.py` |
| KLLM | `baseline/kllm/preprocessing.py` | `baseline/kllm/train.py` |

The actual preprocessing implementation is in `train/preprocessing.py`, and the
actual training loop and recovery implementation are in `train/train.py`. Baselines
import these modules and select their own representation/objective. `third_party/colmlm` contains the
research dependency snapshot used for the common optimizer, model, data collator
and Co-LMLM objective; its upstream README is retained. Previous implementations
remain available in Git history; the current tree maintains one shared runtime.

Use Python 3.12, a CUDA-compatible PyTorch/FlashAttention build, and conda:

```bash
export FCP_WORK_DIR=/path/to/work
export CONDA_PKGS_DIRS="$FCP_WORK_DIR/cache/conda"
export PIP_CACHE_DIR="$FCP_WORK_DIR/cache/pip"
export HF_HOME="$FCP_WORK_DIR/cache/huggingface"
export TMPDIR="$FCP_WORK_DIR/tmp"
mkdir -p "$TMPDIR"
conda create -p "$FCP_WORK_DIR/envs/fcp8k" python=3.12 -y
conda activate "$FCP_WORK_DIR/envs/fcp8k"
python -m pip install -r requirements-training.txt
```

From the repository root, choose the entrypoint for your method:

```bash
python train/preprocessing.py --output-dir "$FCP_WORK_DIR/fcp" --shards 0,1 --limit 10000 --workers 2
# Eight GPU processes; first save, then resume the smoke checkpoint.
torchrun --standalone --nproc_per_node=8 train/train.py --data-dir "$FCP_WORK_DIR/fcp" --checkpoint-root "$FCP_WORK_DIR/checkpoints" --smoke --stop-step 1
torchrun --standalone --nproc_per_node=8 train/train.py --data-dir "$FCP_WORK_DIR/fcp" --checkpoint-root "$FCP_WORK_DIR/checkpoints" --smoke
python train/preprocessing.py --output-dir "$FCP_WORK_DIR/fcp" --workers 96
torchrun --standalone --nproc_per_node=8 train/train.py --data-dir "$FCP_WORK_DIR/fcp" --checkpoint-root "$FCP_WORK_DIR/checkpoints"
```

For two four-GPU nodes use torchrun `--nnodes=2 --nproc_per_node=4` and matching
rendezvous settings. Full training is blocked until the same eight-GPU entrypoint
passes save/resume smoke. `--check-imports` is only CPU preflight, not GPU smoke.
`--architecture-config /models/SmolLM2-135M/config.json` selects a different model
size while reusing the exact tokenizer and packs. Existing shared matched corpora
can supply a JSON `--runtime-config`: data/checkpoint roots, common hyperparameters,
expected data/training identities and pinned public file hashes. Changed public
code is rejected before training. Cluster schedulers only launch these entrypoints;
fixes must be pushed here, repinned and smoke-tested before full training resumes.

All four methods restore the same verified source-document intervals from the
pinned HF archive, concatenate triples without deduplication, split at source-chunk
boundaries with chunk-local annotations, and add `<end>` only at verified real
ends. Best-fit decreasing packing includes all serialized tokens in the 8192 limit;
document order and output packs are shuffled within 1000-document buffers.
Unmapped text or oversized indivisible chunks fail instead of being truncated.
The selected source budget is 49,131,472 chunks / 20,000,000,040 historical tokens.

Shared settings: random initialization, seed 42, 8 GPUs, global batch 128,
microbatch 2, accumulation 8, LR 5e-4, 2000 warmup steps then constant, AdamW
betas (0.9, 0.95), epsilon 1e-8, weight decay 0.01, clipping 1.0, BF16 weights and
moments. Co-LMLM additionally uses its contrastive objective (weight 0.25,
temperature 0.07); other methods disable it. Checkpoints include exact recovery
state; published inference releases exclude optimizer/RNG state. Future 1.7B and
Gemma runs require their own GPU smoke; no completed GPU validation is implied.

Tests: `python -m unittest discover -s tests -p 'test_training8k.py' -v`.
