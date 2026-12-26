#!/usr/bin/env bash
# Usage: FCP_WORK_DIR=/path/to/work bash install_container_and_additional_package.sh
set -euo pipefail

# Set working directory
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
WORK=${FCP_WORK_DIR:-$HOME/fcp-work}
SIF="$WORK/images/vllm-0.20.0-cu129.sif"

command -v apptainer >/dev/null || { echo "Apptainer is required." >&2; exit 1; }
[[ -f "$REPO/requirement_inference.txt" ]] || {
    echo "Missing $REPO/requirement_inference.txt" >&2
    exit 1
}

# Configure Apptainer cache and temporary directories
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$WORK/cache/apptainer}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-${TMPDIR:-$WORK/tmp}}

# Create directories
mkdir -p "$WORK/images" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# Build the container image
if [[ ! -e "$SIF" ]]; then
    apptainer build "$SIF" docker://vllm/vllm-openai:v0.20.0-cu129
fi

# Verify the container image
apptainer inspect "$SIF" >/dev/null
echo "Image ready: $SIF"

# Install additional dependencies inside the container. No GPU is required.
WORK=$(cd -- "$WORK" && pwd -P)
export APPTAINERENV_FCP_WORK_DIR="$WORK"
export APPTAINERENV_PYTHONNOUSERSITE=1
unset APPTAINERENV_PYTHONPATH

apptainer exec --cleanenv \
    --bind "$WORK:$WORK" \
    --bind "$REPO:$REPO" \
    --pwd "$REPO" \
    "$SIF" bash -seu <<'CONTAINER'
VENV="$FCP_WORK_DIR/envs/inference-v4"
if [[ ! -f "$VENV/pyvenv.cfg" ]]; then
    python3 -m venv --system-site-packages "$VENV"
fi

source "$VENV/bin/activate"
python3 -m pip install -r requirement_inference.txt
echo "Inference environment ready: $VENV"
CONTAINER
