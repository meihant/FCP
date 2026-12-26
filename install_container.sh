#!/usr/bin/env bash
set -euo pipefail

# Set working directory
WORK=${FCP_WORK_DIR:-$HOME/fcp-work}
SIF="$WORK/images/vllm-0.11.2.sif"

# Configure Apptainer cache and temporary directories
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$WORK/cache/apptainer}
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-${TMPDIR:-$WORK/tmp}}

# Create directories
mkdir -p "$WORK/images" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# Build the container image
if [[ ! -e "$SIF" ]]; then
    apptainer build "$SIF" docker://vllm/vllm-openai:v0.11.2
fi

# Verify the container image
apptainer inspect "$SIF" >/dev/null

echo "Image ready: $SIF"
