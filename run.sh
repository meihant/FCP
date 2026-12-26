#!/bin/bash
set -e

# FCP repository root
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(realpath "$0")")}"

# Environment configuration
export FCP_WORK_DIR="${FCP_WORK_DIR:?Please set FCP_WORK_DIR}"
export SIF="$FCP_WORK_DIR/images/vllm-0.20.0-cu129.sif"

export APPTAINERENV_FCP_WORK_DIR="$FCP_WORK_DIR"
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn
if [[ -d "$FCP_WORK_DIR/nltk_data" ]]; then
    export APPTAINERENV_NLTK_DATA="${APPTAINERENV_NLTK_DATA:-$FCP_WORK_DIR/nltk_data}"
fi
if [[ -n "${FACTSCORE_CONFIG:-}" ]]; then
    export APPTAINERENV_FACTSCORE_CONFIG="${APPTAINERENV_FACTSCORE_CONFIG:-$FACTSCORE_CONFIG}"
fi

unset APPTAINERENV_PYTHONPATH

# Launch container, activate venv, and run Python
exec apptainer exec --nv --cleanenv \
    --bind "$FCP_WORK_DIR:$FCP_WORK_DIR" \
    --bind "$PWD:$PWD" \
    --pwd "$PWD" \
    "$SIF" \
    bash -c '
        set -e

        source "$FCP_WORK_DIR/envs/inference-v4/bin/activate"

        export FCP_CHECKPOINT="$FCP_WORK_DIR/models/FCP-360M"
        export FCP_EXTRACTOR="$FCP_WORK_DIR/models/Qwen3-8B"
        export FCP_RERANKER="$FCP_WORK_DIR/models/Qwen3-Reranker-4B"

        exec python -u "$@"
    ' bash "$@"
