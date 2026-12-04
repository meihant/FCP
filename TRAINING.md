# Document-restored 8k training

Training entrypoints:

| Method | Preprocessing | Training |
|---|---|---|
| FCP | `train/preprocessing.py` | `train/train.py` |
| Vanilla | `baseline/vanilla/prepare_corpus.py` | `baseline/vanilla/train_model.py` |
| Co-LMLM | `baseline/colmlm/prepare_corpus.py` | `baseline/colmlm/train_model.py` |
| KLLM | `baseline/kllm/prepare_corpus.py` | `baseline/kllm/train_model.py` |

FCP's complete workflows live in `train/preprocessing.py` and `train/train.py`,
without importing `baseline/`. Baseline-only adapters in `baseline/common/` reuse
those functions. Each method owns its tokenizer and corpus directory: FCP registers
its four triple markers plus `<end>`, Vanilla adds `<end>`, and Co-LMLM/KLLM add
only their own structural markers. Within one method, SmolLM2 model sizes reuse
its exact tokenizer and packs; Gemma uses a separate native tokenizer.
The training backend is referenced as a pinned external dependency.

Use Python 3.12, a CUDA-compatible PyTorch/FlashAttention build, and conda:

```bash
export FCP_WORK_DIR=/path/to/work
export CONDA_PKGS_DIRS="$FCP_WORK_DIR/cache/conda"
export PIP_CACHE_DIR="$FCP_WORK_DIR/cache/pip"
export HF_HOME="$FCP_WORK_DIR/cache/huggingface"
export TMPDIR="$FCP_WORK_DIR/tmp"
export LMLM_PROJECT_DIR="$FCP_WORK_DIR/runtime"
export NLTK_DATA="$FCP_WORK_DIR/cache/nltk"
mkdir -p "$TMPDIR" "$NLTK_DATA" "$FCP_WORK_DIR/dependencies"
conda create -p "$FCP_WORK_DIR/envs/fcp8k" python=3.12 -y
conda activate "$FCP_WORK_DIR/envs/fcp8k"
python -m pip install -r requirements-training.txt
git clone https://github.com/lil-lab/Co-LMLM.git "$FCP_WORK_DIR/dependencies/Co-LMLM"
git -C "$FCP_WORK_DIR/dependencies/Co-LMLM" checkout 5c69b338c8259bd35db6f58397406aa74e0beba1
export FCP_COLMLM_SRC="$FCP_WORK_DIR/dependencies/Co-LMLM/src"
```

From the repository root, choose the entrypoint for your method:

```bash
python train/preprocessing.py --output-dir "$FCP_WORK_DIR/fcp" --limit 64 --workers 96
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
size while reusing that method's exact tokenizer and packs. Existing matched corpora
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

For a new Gemma corpus, add `--tokenizer-model google/gemma-3-1b-pt` to the preprocessing command and use a separate output directory. Source-budget counting remains SmolLM2 for identical source selection. Gemma adds a native BOS per document fragment and Co-LMLM question; `<end>` marks only a verified original-document end. Existing verified tokenizers can be reused through their corpus protocol.

Capacity probes use the same distributed training loop and real pilot packs. Run each candidate in a fresh process (for example, `torchrun --standalone --nproc-per-node=1` for single-GPU capacity) with `--capacity-batch-size 2` (then 4, 8, 16, 32, 64, doubling until CUDA OOM). This benchmark temporarily uses one microbatch per update and writes `CAPACITY_READY.json`; it never changes the normal global batch of 128 or creates training checkpoints. Compare measured throughput and all-rank peak memory after three warmup updates.
