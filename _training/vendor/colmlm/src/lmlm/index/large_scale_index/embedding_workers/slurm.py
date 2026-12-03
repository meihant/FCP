"""SLURM utilities for large-scale embedding job submission and monitoring."""

import json
import os
import subprocess
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

from consts import TMP_DIR
from lmlm.index.large_scale_index.embedding_workers.config import LargeScaleIndexConfig, SlurmResourceSpec
from lmlm.index.large_scale_index.embedding_workers.task import Task


class SlurmJobStatus:
    """Parsed status of a slurm job."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    NODE_FAIL = "NODE_FAIL"
    OUT_OF_MEMORY = "OUT_OF_MEMORY"
    PREEMPTED = "PREEMPTED"
    UNKNOWN = "UNKNOWN"


_STATUS_MAP = {
    "PENDING": SlurmJobStatus.PENDING,
    "RUNNING": SlurmJobStatus.RUNNING,
    "COMPLETED": SlurmJobStatus.COMPLETED,
    "FAILED": SlurmJobStatus.FAILED,
    "CANCELLED": SlurmJobStatus.CANCELLED,
    "CANCELLED+": SlurmJobStatus.CANCELLED,
    "TIMEOUT": SlurmJobStatus.TIMEOUT,
    "NODE_FAIL": SlurmJobStatus.NODE_FAIL,
    "OUT_OF_ME+": SlurmJobStatus.OUT_OF_MEMORY,
    "OUT_OF_MEMORY": SlurmJobStatus.OUT_OF_MEMORY,
    "PREEMPTED": SlurmJobStatus.PREEMPTED,
}


def get_current_commit() -> Optional[str]:
    """Get the current commit hash of the local repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def check_jobs_batch(job_ids: list[str]) -> dict[str, str]:
    """Check status of multiple slurm jobs in a single sacct call.

    Handles both plain job IDs and array element IDs (e.g., '12345_3').
    For array elements, queries by base array ID for efficiency.

    Returns a dict mapping job_id -> SlurmJobStatus.
    """
    if not job_ids:
        return {}

    job_ids_set = set(job_ids)
    base_ids = {jid.split("_")[0] for jid in job_ids}

    try:
        result = subprocess.run(
            [
                "sacct",
                "-j", ",".join(base_ids),
                "--format=JobID,State",
                "--noheader",
                "--parsable2",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.warning(f"sacct batch query failed: {result.stderr}")
            return {jid: SlurmJobStatus.UNKNOWN for jid in job_ids}

        results = {}
        for line in result.stdout.strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            job_id_part = parts[0].strip()
            state = parts[1].strip().split()[0] if parts[1].strip() else ""

            if "." not in job_id_part and job_id_part in job_ids_set:
                results[job_id_part] = _STATUS_MAP.get(state, SlurmJobStatus.UNKNOWN)

        for jid in job_ids:
            if jid not in results:
                results[jid] = SlurmJobStatus.UNKNOWN

        return results

    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Failed batch job check: {e}")
        return {jid: SlurmJobStatus.UNKNOWN for jid in job_ids}


def cancel_jobs(job_ids: list[str]) -> None:
    """Cancel slurm jobs."""
    if not job_ids:
        return
    base_ids = list({jid.split("_")[0] for jid in job_ids})
    try:
        subprocess.run(
            ["scancel"] + base_ids,
            capture_output=True,
            text=True,
            timeout=30,
        )
        logger.info(f"Cancelled {len(base_ids)} slurm job arrays")
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Failed to cancel jobs: {e}")


def update_array_throttle(base_job_id: str, new_max_concurrent: int) -> bool:
    """Update the ArrayTaskThrottle for a SLURM job array via scontrol."""
    try:
        result = subprocess.run(
            [
                "scontrol", "update",
                f"JobId={base_job_id}",
                f"ArrayTaskThrottle={new_max_concurrent}",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Failed to update array {base_job_id} throttle: {e}")
        return False


def write_manifest(
        tasks: list[Task],
        config: LargeScaleIndexConfig,
        manifest_dir: Path,
) -> Path:
    """Write a job array manifest mapping array indices to task info."""
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "tasks": [
            {
                "array_index": i,
                "task_id": task.task_id,
                "task_hash": task.task_hash,
                "relative_path": task.relative_path,
                "annotations_dir": str(config.annotations_base_dir / task.relative_path),
                "output_dir": str(
                    _get_output_dir_for_relative_path(config.output_base_dir, task.relative_path)
                ),
            }
            for i, task in enumerate(tasks)
        ],
    }

    manifest_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    manifest_path = manifest_dir / f"manifest_{manifest_id}.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


def _get_output_dir_for_relative_path(output_base_dir: Path, relative_path: str) -> Path:
    """Compute output dir, replacing 'annotations' leaf with 'embeddings'."""
    from lmlm.index.large_scale_index.embedding_workers.task import get_output_dir_for_task
    return get_output_dir_for_task(output_base_dir, relative_path)


def generate_array_slurm_script(
        config: LargeScaleIndexConfig,
        resource: SlurmResourceSpec,
        manifest_path: Path,
        log_dir: Path,
        commit_hash: str,
        array_size: int,
        max_concurrent_override: Optional[int] = None,
) -> str:
    """Generate a slurm job array script for a batch of embedding tasks."""
    worker_script = "src/lmlm/index/large_scale_index/embedding_workers/worker.py"

    partition_str = ",".join(resource.partitions)
    constraint_str = "|".join(resource.gpu_types)
    max_index = array_size - 1
    max_concurrent = max_concurrent_override if max_concurrent_override is not None else resource.max_concurrent_tasks

    # Common worker args (same for all array elements)
    common_worker_args = [
        f"embedding_dtype={config.embedding_dtype}",
        f"num_workers={config.num_workers}",
    ]
    if config.asker is not None:
        common_worker_args.append(f"asker.encoder_model_name={config.asker.encoder_model_name}")
        if config.asker.encoder_device is not None:
            common_worker_args.append(f"asker.encoder_device={config.asker.encoder_device}")
        common_worker_args.append(f"asker.encoder_batch_size={config.asker.encoder_batch_size}")
    elif config.retriever is not None:
        common_worker_args.append(f"retriever.model_path={config.retriever.model_path}")
        common_worker_args.append(f"retriever.torch_dtype={config.retriever.torch_dtype}")
        common_worker_args.append(f"retriever.trust_remote_code={config.retriever.trust_remote_code}")
        if config.retriever.attn_implementation is not None:
            common_worker_args.append(f"retriever.attn_implementation={config.retriever.attn_implementation}")
        common_worker_args.append(f"retriever.max_seq_length={config.retriever.max_seq_length}")
        common_worker_args.append(f"retriever.device={config.retriever.device}")
        common_worker_args.append(f"retriever.batch_size={config.retriever.batch_size}")

    common_args_str = " ".join(f'"--{arg}"' for arg in common_worker_args)

    script = f'''#!/bin/bash -l
#SBATCH --job-name=embed_array
#SBATCH --output={log_dir}/%x_%A_%a.out
#SBATCH --error={log_dir}/%x_%A_%a.err
#SBATCH --partition={partition_str}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:{resource.num_gpus}
#SBATCH --constraint="{constraint_str}"
#SBATCH --cpus-per-task={resource.cpus}
#SBATCH --mem={resource.memory}
#SBATCH --time={resource.time_limit}
#SBATCH --array=0-{max_index}%{max_concurrent}
{f'#SBATCH --exclude={",".join(resource.exclude_nodes)}' if resource.exclude_nodes else ''}
# ==============================================================================
# Auto-generated Large-Scale Embedding Job Array Script
# Generated: {datetime.now().isoformat()}
# Array size: {array_size}, max concurrent: {max_concurrent}
# ==============================================================================

set -e

MANIFEST_FILE="{manifest_path}"
COMMIT_HASH="{commit_hash}"
REPO_URL="{config.repo_url}"

# --- Read per-task info from manifest using array task ID ---
ANNOTATIONS_DIR=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['annotations_dir'])")
OUTPUT_DIR=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['output_dir'])")
TASK_ID=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['task_id'])")
TASK_HASH=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['task_hash'])")

# --- Create unique temporary workspace ---
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RANDOM_HASH=$(openssl rand -hex 4)
JOB_WORKSPACE="/scratch/${{USER}}/embed_${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}_${{TIMESTAMP}}_${{RANDOM_HASH}}"

echo "=============================================="
echo "SLURM Array Job ID: ${{SLURM_ARRAY_JOB_ID}}"
echo "SLURM Array Task ID: ${{SLURM_ARRAY_TASK_ID}}"
echo "Task: ${{TASK_ID}} (hash: ${{TASK_HASH}})"
echo "Annotations dir: ${{ANNOTATIONS_DIR}}"
echo "Output dir: ${{OUTPUT_DIR}}"
echo "Node: ${{SLURMD_NODENAME}}"
echo "Commit: ${{COMMIT_HASH}}"
echo "Workspace: ${{JOB_WORKSPACE}}"
echo "=============================================="

# --- Cleanup function ---
cleanup() {{
    local exit_code=$?
    echo "=============================================="
    echo "Job finished with exit code: ${{exit_code}}"
    echo "Cleaning up workspace: ${{JOB_WORKSPACE}}"
    rm -rf "${{JOB_WORKSPACE}}"
    echo "Cleanup complete."
    echo "=============================================="
}}
trap cleanup EXIT

# --- Clone and setup ---
mkdir -p "${{JOB_WORKSPACE}}"
GIT_CLONE_ATTEMPTS=3
for attempt in $(seq 1 ${{GIT_CLONE_ATTEMPTS}}); do
    rm -rf "${{JOB_WORKSPACE}}/repo"
    if git clone --quiet "${{REPO_URL}}" "${{JOB_WORKSPACE}}/repo"; then
        break
    fi
    if [ ${{attempt}} -lt ${{GIT_CLONE_ATTEMPTS}} ]; then
        echo "git clone failed (attempt ${{attempt}}/${{GIT_CLONE_ATTEMPTS}}), retrying in 30s..."
        sleep 30
    else
        echo "git clone failed after ${{GIT_CLONE_ATTEMPTS}} attempts"
        exit 1
    fi
done
cd "${{JOB_WORKSPACE}}/repo"
git checkout --quiet "${{COMMIT_HASH}}"
echo "Repository ready at commit $(git rev-parse --short HEAD)"

export PYTHONPATH="${{JOB_WORKSPACE}}/repo/src:${{PYTHONPATH}}"

# Isolate torch/flashinfer compilation caches per job
export TORCHINDUCTOR_CACHE_DIR="${{JOB_WORKSPACE}}/torch_inductor_cache"
export FLASHINFER_CACHE_DIR="${{JOB_WORKSPACE}}/flashinfer_cache"
export FLASHINFER_JIT_DIR="${{JOB_WORKSPACE}}/flashinfer_cache"

echo "Syncing Python environment with uv..."
echo "UV_CACHE_DIR=${{UV_CACHE_DIR}}"
UV_SYNC_ATTEMPTS=3
for attempt in $(seq 1 ${{UV_SYNC_ATTEMPTS}}); do
    if uv sync; then
        break
    fi
    if [ ${{attempt}} -lt ${{UV_SYNC_ATTEMPTS}} ]; then
        echo "uv sync failed (attempt ${{attempt}}/${{UV_SYNC_ATTEMPTS}}), retrying in 60s..."
        sleep 60
    else
        echo "uv sync failed after ${{UV_SYNC_ATTEMPTS}} attempts"
        exit 1
    fi
done

# --- CUDA sanity check (after env setup) ---
echo ""
echo "--- CUDA sanity check ---"
uv run python -c "import torch; [torch.cuda.set_device(i) for i in range(torch.cuda.device_count())]; print(f'CUDA OK: {{torch.cuda.device_count()}} device(s) accessible')" 2>&1 || {{
    echo "ERROR: CUDA devices on ${{SLURMD_NODENAME}} are not accessible. Exiting."
    exit 1
}}
echo ""

# --- Run worker ---
COMMON_ARGS=({common_args_str})
TASK_ARGS=("--annotations_dir=${{ANNOTATIONS_DIR}}" "--output_dir=${{OUTPUT_DIR}}")
WORKER_ARGS=("${{COMMON_ARGS[@]}}" "${{TASK_ARGS[@]}}")
echo "Starting embedding worker for task ${{TASK_ID}}..."
echo "Command: uv run ${{JOB_WORKSPACE}}/repo/{worker_script} ${{WORKER_ARGS[@]}}"
echo "=============================================="
uv run "${{JOB_WORKSPACE}}/repo/{worker_script}" "${{WORKER_ARGS[@]}}"
echo "=============================================="
echo "Embedding worker completed successfully!"
'''
    return script


def submit_job_array(
        tasks: list[Task],
        config: LargeScaleIndexConfig,
        resource: SlurmResourceSpec,
        commit_hash: str,
        max_concurrent_override: Optional[int] = None,
) -> Optional[str]:
    """Submit a slurm job array for a batch of embedding tasks.

    Returns the base array job ID if successful, None otherwise.
    Each task will be assigned array element ID '{base_job_id}_{index}'.
    """
    manifest_path = write_manifest(tasks, config, config.manifests_dir)

    config.log_dir.mkdir(parents=True, exist_ok=True)

    script_content = generate_array_slurm_script(
        config=config,
        resource=resource,
        manifest_path=manifest_path,
        log_dir=config.log_dir,
        commit_hash=commit_hash,
        array_size=len(tasks),
        max_concurrent_override=max_concurrent_override,
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False,
                                     dir=str(TMP_DIR)) as f:
        f.write(script_content)
        script_path = f.name

    try:
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        result = subprocess.run(
            ["sbatch", script_path],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )

        if result.returncode == 0 and "Submitted batch job" in result.stdout:
            base_job_id = result.stdout.strip().split()[-1]
            actual_max_concurrent = (
                max_concurrent_override if max_concurrent_override is not None
                else resource.max_concurrent_tasks
            )
            logger.info(
                f"Submitted job array {base_job_id} with {len(tasks)} tasks "
                f"(max concurrent: {actual_max_concurrent}) on {resource.resource_key}"
            )
            return base_job_id
        else:
            logger.error(f"Failed to submit job array: {result.stderr}")
            return None

    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.error(f"Failed to submit job array: {e}")
        return None
    finally:
        Path(script_path).unlink(missing_ok=True)
