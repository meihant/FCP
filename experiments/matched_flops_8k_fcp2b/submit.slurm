#!/bin/bash
#SBATCH --account=nn9851k
#SBATCH --partition=accel
#SBATCH --job-name=mf8k-base
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --time=48:00:00
set -euo pipefail
METHOD="$1"
ROOT=/cluster/work/projects/nn9851k/mht/training_runs/matched_flops_8k_fcp2b/$METHOD
mkdir -p "$ROOT/checkpoints"
RUNTIME=/cluster/projects/nn9851k/mht/experiments/train8k_methods_20261204/plans/${METHOD}_runtime.json
DATA=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["data_root"])' "$RUNTIME")
srun python3 -u /cluster/projects/nn9851k/mht/Dstrain/smolLM-sft/FCP/baseline/${METHOD}/train_model.py --data-dir "$DATA" --checkpoint-root "$ROOT/checkpoints" --stop-step 4555
