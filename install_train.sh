#!/usr/bin/env bash
# Extend the existing FCP runtime with the pretraining dependencies.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export FCP_WORK_DIR="${FCP_WORK_DIR:?Set FCP_WORK_DIR to your absolute work directory}"
if [[ ! -f "$FCP_WORK_DIR/envs/inference-v4/bin/activate" || ! -f "$FCP_WORK_DIR/images/vllm-0.20.0-cu129.sif" ]]; then
    bash install_container.sh
fi

# Training and corpus preparation both verify this checkout at runtime.
repo="$FCP_WORK_DIR/dependencies/Co-LMLM"
revision=5c69b338c8259bd35db6f58397406aa74e0beba1
if [[ ! -e "$repo" ]]; then
    mkdir -p "$(dirname "$repo")"
    git clone https://github.com/lil-lab/Co-LMLM.git "$repo"
    git -C "$repo" checkout --detach "$revision"
fi
if [[ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]] ||
   ! git -C "$repo" diff --quiet "$revision" -- src; then
    echo "Expected an unmodified Co-LMLM src at $revision in $repo" >&2
    exit 1
fi

# FlashAttention source builds import wheel and the image's torch during setup.
export APPTAINERENV_NVCC_THREADS="${NVCC_THREADS:-1}"
export APPTAINERENV_MAX_JOBS="${MAX_JOBS:-4}"
export APPTAINERENV_PIP_CACHE_DIR="$FCP_WORK_DIR/cache/pip"
if [[ -n "${FLASH_ATTN_CUDA_ARCHS:-}" ]]; then
    export APPTAINERENV_FLASH_ATTN_CUDA_ARCHS="$FLASH_ATTN_CUDA_ARCHS"
fi
bash run.sh -m pip install wheel==0.45.1
bash run.sh -m pip install --no-build-isolation -r requirement_train.txt
bash run.sh train/train.py --check-imports \
    --data-dir "$FCP_WORK_DIR/data" --checkpoint-root "$FCP_WORK_DIR/checkpoints"
