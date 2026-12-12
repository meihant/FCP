#!/bin/bash
#SBATCH --account=nn9851k
#SBATCH --partition=accel
#SBATCH --job-name=mf8k-vanilla
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
set -euo pipefail
module --force purge
module load NRIS/GPU
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="/cluster/work/projects/nn9851k/mht/cache/tmp/mf8k-$SLURM_JOB_ID"
export TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor" VLLM_CACHE_ROOT="$TMPDIR/vllm"
mkdir -p "$TMPDIR"
mf_repository=$(python3.11 -c 'import json,sys; print(json.load(open(sys.argv[1]))["repository"])' "$1")
exec python3.11 -B -u "$mf_repository/experiments/matched_flops_8k_fcp2b/run_experiment.py" --plan "$1" --stage "$2"
