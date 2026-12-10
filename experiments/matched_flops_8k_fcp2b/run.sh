#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
python3 "$HERE/plan.py" --out "$HERE/PLAN.json"
for m in vanilla kllm colmlm; do sbatch "$HERE/submit.slurm" "$m"; done
