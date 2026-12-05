#!/usr/bin/env bash
# Run from any directory; all resource paths are explicit caller inputs.
set -euo pipefail
ABLATION_CODE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VARIANT="${1:?Usage: run_training.sh kllm|random-text|random-triple}"
shift
: "${BASE_CONFIG:?Set BASE_CONFIG to the prepared local configuration/tokenizer directory}"
: "${TRAIN_DATA:?Set TRAIN_DATA to the input JSONL directory}"
: "${TRAIN_OUTPUT:?Set TRAIN_OUTPUT to the model output directory}"
: "${TRAIN_WORK:?Set TRAIN_WORK to a writable work/cache directory}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$TRAIN_WORK/cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$TRAIN_WORK/cache/datasets}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$TRAIN_WORK/cache}"
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
PER_DEVICE_BATCH="${PER_DEVICE_BATCH:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
if (( NNODES * NPROC_PER_NODE * PER_DEVICE_BATCH * GRAD_ACCUM != 512 )); then
    echo 'The historical recipes require a global batch of 512 samples.' >&2
    exit 2
fi
LAUNCH=(--nnodes "$NNODES" --nproc_per_node "$NPROC_PER_NODE")
if (( NNODES == 1 )); then
    LAUNCH+=(--standalone)
else
    : "${RDZV_ENDPOINT:?Set RDZV_ENDPOINT to host:port for distributed launch}"
    LAUNCH+=(--node_rank "${NODE_RANK:?Set NODE_RANK}" --rdzv_backend c10d
             --rdzv_endpoint "$RDZV_ENDPOINT" --rdzv_id "${RDZV_ID:-ablation}")
fi
case "$VARIANT" in
    kllm)
        SCRIPT=train_smollm2_kllm.py
        # Complete cosine decay within the same nominal 2B budget as both controls.
        EXTRA=(--max_steps 9756 --save_steps 500 --save_total_limit 2)
        ;;
    random-text)
        SCRIPT=train_smollm2_random_text.py
        EXTRA=(--max_steps 9756 --save_steps 500 --save_total_limit 2 --prefix_mode random
               --random_prefix_seed 42 --random_text_pool "${DONOR_POOL:?Set DONOR_POOL}")
        ;;
    random-triple)
        SCRIPT=train_smollm2_random_triple.py
        EXTRA=(--max_steps 9756 --save_steps 500 --save_total_limit 2 --prefix_mode random
               --random_prefix_seed 42 --random_triple_pool "${DONOR_POOL:?Set DONOR_POOL}")
        ;;
    *) echo "Unknown variant: $VARIANT" >&2; exit 2 ;;
esac
exec torchrun "${LAUNCH[@]}" "$ABLATION_CODE_DIR/$SCRIPT" \
    --workdir "$TRAIN_WORK" --base_model "$BASE_CONFIG" \
    --data_file "$TRAIN_DATA" --output_dir "$TRAIN_OUTPUT" \
    --cutoff_len 4096 --per_device_train_batch_size "$PER_DEVICE_BATCH" \
    --gradient_accumulation_steps "$GRAD_ACCUM" --learning_rate 5e-4 \
    --warmup_ratio 0.03 --weight_decay 0.1 --max_grad_norm 1.0 \
    --logging_steps 50 --dataloader_num_workers 4 --bf16 --seed 42 \
    "${EXTRA[@]}" "$@"
