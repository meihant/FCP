#!/usr/bin/env bash
set -euo pipefail

# Set the working directory
WORK=${FCP_WORK_DIR:-$HOME/fcp-work}
MODEL_DIR="$WORK/models"

# Configure Hugging Face cache
export HF_HOME=${HF_HOME:-$WORK/cache/huggingface}

# Create directories
mkdir -p "$MODEL_DIR" "$HF_HOME"

# Download FCP generator
hf download "${FCP_MODEL_ID:-anonymous-review-0/FCP-360M}" \
    --local-dir "$MODEL_DIR/FCP-360M"

# Download triple extractor
hf download Qwen/Qwen3-8B \
    --revision b968826d9c46dd6066d109eabc6255188de91218 \
    --local-dir "$MODEL_DIR/Qwen3-8B"

# Download reranker
hf download Qwen/Qwen3-Reranker-4B \
    --revision 22e683669bc0f0bd69640a1354a6d0aebcfeede5 \
    --local-dir "$MODEL_DIR/Qwen3-Reranker-4B"

echo "Models downloaded to $MODEL_DIR"
