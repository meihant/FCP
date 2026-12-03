import json
import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from loguru import logger

from annotation.annotate.large_scale_annotation.config import (
    AnnotatorType,
    LargeScaleAnnotationConfig,
    SlurmResourceSpec,
)
from annotation.annotate.large_scale_annotation.task import Task
from consts import TMP_DIR

# Mapping from AnnotatorType to the worker's annotator type string
ANNOTATOR_TYPE_TO_WORKER_SCRIPT = {
    AnnotatorType.MLM: "src/annotation/annotate/large_scale_annotation/worker.py",
    AnnotatorType.QUESTION_HYBRID: "src/annotation/annotate/large_scale_annotation/worker.py",
    AnnotatorType.GEMINI: "src/annotation/annotate/large_scale_annotation/worker.py",
}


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


@dataclass
class SlurmJobInfo:
    status: str = SlurmJobStatus.UNKNOWN
    exit_code: str = ""
    node: str = ""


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


def check_job_status(job_id: str) -> str:
    """Check the status of a slurm job using sacct.

    Returns one of the SlurmJobStatus constants.
    """
    try:
        result = subprocess.run(
            ["sacct", "-j", job_id, "--format=State", "--noheader", "--parsable2"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.warning(f"sacct failed for job {job_id}: {result.stderr}")
            return SlurmJobStatus.UNKNOWN

        lines = [line.strip() for line in result.stdout.strip().split("\n") if line.strip()]
        if not lines:
            return SlurmJobStatus.UNKNOWN

        # The first line is the overall job status
        status = lines[0].split()[0] if lines[0] else SlurmJobStatus.UNKNOWN

        status_map = {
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
        return status_map.get(status, SlurmJobStatus.UNKNOWN)

    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Failed to check job {job_id}: {e}")
        return SlurmJobStatus.UNKNOWN


def check_jobs_batch(job_ids: list[str]) -> dict[str, SlurmJobInfo]:
    """Check status of multiple slurm jobs in a single sacct call.

    Handles both plain job IDs and array element IDs (e.g., '12345_3').
    For array elements, queries by base array ID for efficiency.

    Returns a dict mapping job_id -> SlurmJobInfo.
    """
    if not job_ids:
        return {}

    job_ids_set = set(job_ids)

    # Extract unique base IDs for efficient sacct query.
    # Array element IDs look like '12345_3'; plain IDs have no underscore.
    base_ids = set()
    for jid in job_ids:
        base_ids.add(jid.split("_")[0])

    try:
        result = subprocess.run(
            [
                "sacct",
                "-j", ",".join(base_ids),
                "--format=JobID,State,ExitCode,NodeList",
                "--noheader",
                "--parsable2",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            logger.warning(f"sacct batch query failed: {result.stderr}")
            return {jid: SlurmJobInfo() for jid in job_ids}

        status_map = {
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
            exit_code = parts[2].strip() if len(parts) > 2 else ""
            node = parts[3].strip() if len(parts) > 3 else ""

            # Only take entries matching our tracked IDs (not steps like jobid.batch)
            if "." not in job_id_part and job_id_part in job_ids_set:
                results[job_id_part] = SlurmJobInfo(
                    status=status_map.get(state, SlurmJobStatus.UNKNOWN),
                    exit_code=exit_code,
                    node=node,
                )

        # Fill in UNKNOWN for any jobs not found in output
        for jid in job_ids:
            if jid not in results:
                results[jid] = SlurmJobInfo()

        return results

    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Failed batch job check: {e}")
        return {jid: SlurmJobInfo() for jid in job_ids}


def cancel_jobs(job_ids: list[str]) -> None:
    """Cancel slurm jobs.

    For array element IDs (e.g., '12345_3'), cancels by base array ID
    for efficiency (scancel <base_id> cancels the entire array).
    """
    if not job_ids:
        return
    # Deduplicate to base array IDs to cancel whole arrays at once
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
    """Update the ArrayTaskThrottle for a SLURM job array via scontrol.

    This dynamically changes how many array elements can run concurrently,
    without cancelling or resubmitting the array.
    """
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
        if result.returncode == 0:
            return True
        else:
            logger.warning(f"Failed to update array {base_job_id} throttle: {result.stderr}")
            return False
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        logger.warning(f"Failed to update array {base_job_id} throttle: {e}")
        return False


def write_manifest(
        tasks: list[Task],
        tasks_dir: Path,
        manifest_dir: Path,
) -> Path:
    """Write a job array manifest mapping array indices to task info.

    The manifest is read by each array element's worker script to determine
    which task to process based on $SLURM_ARRAY_TASK_ID.
    """
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "tasks": [
            {
                "array_index": i,
                "task_id": task.task_id,
                "task_hash": task.task_hash,
                "task_ids_file": str(
                    tasks_dir / task.task_dir_name / (
                        "task_shard.json" if task.shard_filename is not None else "task_ids.json"
                    )
                ),
                "output_dir": str(tasks_dir / task.task_dir_name / "output"),
            }
            for i, task in enumerate(tasks)
        ],
    }

    manifest_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    manifest_path = manifest_dir / f"manifest_{manifest_id}.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


def generate_array_slurm_script(
        config: LargeScaleAnnotationConfig,
        resource: SlurmResourceSpec,
        manifest_path: Path,
        log_dir: Path,
        commit_hash: str,
        array_size: int,
        max_concurrent_override: Optional[int] = None,
        config_snapshot_path: Optional[Path] = None,
        shard_repo_id: Optional[str] = None,
        shard_revision: Optional[str] = None,
) -> str:
    """Generate a slurm job array script for a batch of annotation tasks.

    Each array element reads its task info from the manifest file using
    $SLURM_ARRAY_TASK_ID as the index.
    """
    config_snapshot_path = config_snapshot_path or config.config_snapshot_path
    worker_script = ANNOTATOR_TYPE_TO_WORKER_SCRIPT[config.annotator_type]

    partition_str = ",".join(resource.partitions)
    constraint_str = "|".join(resource.gpu_types)
    max_index = array_size - 1
    max_concurrent = max_concurrent_override if max_concurrent_override is not None else resource.max_concurrent_tasks

    # Common worker args (same for all array elements)
    common_worker_args = [
        f"annotator_type={config.annotator_type.name}",
        f"annotator_config_path={config_snapshot_path}",
        f"dataset.name={config.dataset.name}",
        f"dataset.split={config.dataset.split}",
        f"dataset.text_column={config.dataset.text_column}",
    ]
    if config.dataset.subset is not None:
        common_worker_args.append(f"dataset.subset={config.dataset.subset}")
    if config.dataset.id_column is not None:
        common_worker_args.append(f"dataset.id_column={config.dataset.id_column}")
    if config.save_every_n is not None:
        common_worker_args.append(f"save_every_n={config.save_every_n}")
    common_worker_args.append(f"save_full_responses={config.save_full_responses}")
    common_worker_args.append(f"cache_max_shard_size_bytes={config.cache_max_shard_size_bytes}")

    # Shard-mode args (shard_repo_id/shard_revision are always set when shard_mode=True,
    # but we guard defensively since they're Optional parameters)
    if config.shard_mode:
        common_worker_args.append("shard_mode=True")
        if shard_repo_id is not None:
            common_worker_args.append(f"repo_id={shard_repo_id}")
        if shard_revision is not None:
            common_worker_args.append(f"revision={shard_revision}")

    if not config.dataset.add_unique_ids:
        # pyrallis supports dot-notation for nested dataclass fields (same as dataset.name, etc. above)
        common_worker_args.append("dataset.add_unique_ids=False")

    common_args_str = " ".join(f'"--{arg}"' for arg in common_worker_args)

    script = f'''#!/bin/bash -l
#SBATCH --job-name=annot_array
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
# Auto-generated Large-Scale Annotation Job Array Script
# Generated: {datetime.now().isoformat()}
# Array size: {array_size}, max concurrent: {max_concurrent}
# ==============================================================================

set -e

MANIFEST_FILE="{manifest_path}"
COMMIT_HASH="{commit_hash}"
REPO_URL="{config.repo_url}"

# --- Read per-task info from manifest using array task ID ---
TASK_IDS_FILE=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['task_ids_file'])")
TASK_OUTPUT_DIR=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['output_dir'])")
TASK_ID=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['task_id'])")
TASK_HASH=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['task_hash'])")

# --- Create unique temporary workspace ---
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RANDOM_HASH=$(openssl rand -hex 4)
JOB_WORKSPACE="/scratch/${{USER}}/annot_${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}_${{TIMESTAMP}}_${{RANDOM_HASH}}"

echo "=============================================="
echo "SLURM Array Job ID: ${{SLURM_ARRAY_JOB_ID}}"
echo "SLURM Array Task ID: ${{SLURM_ARRAY_TASK_ID}}"
echo "Task: ${{TASK_ID}} (hash: ${{TASK_HASH}})"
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

# Isolate torch/vLLM/flashinfer compilation caches per job to prevent concurrent
# workers from corrupting each other's cache (causes cudaErrorIllegalInstruction
# and cudaErrorIllegalAddress in vLLM).
export TORCHINDUCTOR_CACHE_DIR="${{JOB_WORKSPACE}}/torch_inductor_cache"
export VLLM_CACHE_ROOT="${{JOB_WORKSPACE}}/vllm_cache"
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
TASK_ARGS=("--task_ids_file=${{TASK_IDS_FILE}}" "--output_dir=${{TASK_OUTPUT_DIR}}")
WORKER_ARGS=("${{COMMON_ARGS[@]}}" "${{TASK_ARGS[@]}}")
echo "Starting annotation worker for task ${{TASK_ID}}..."
echo "Command: uv run ${{JOB_WORKSPACE}}/repo/{worker_script} ${{WORKER_ARGS[@]}}"
echo "=============================================="
uv run "${{JOB_WORKSPACE}}/repo/{worker_script}" "${{WORKER_ARGS[@]}}"
echo "=============================================="
echo "Annotation worker completed successfully!"
'''
    return script


def submit_job_array(
        tasks: list[Task],
        config: LargeScaleAnnotationConfig,
        resource: SlurmResourceSpec,
        commit_hash: str,
        max_concurrent_override: Optional[int] = None,
        tasks_dir: Optional[Path] = None,
        manifests_dir: Optional[Path] = None,
        log_dir: Optional[Path] = None,
        config_snapshot_path: Optional[Path] = None,
        shard_repo_id: Optional[str] = None,
        shard_revision: Optional[str] = None,
) -> Optional[str]:
    """Submit a slurm job array for a batch of annotation tasks.

    Returns the base array job ID if successful, None otherwise.
    Each task will be assigned array element ID '{base_job_id}_{index}'.
    """
    tasks_dir = tasks_dir or config.tasks_dir
    manifests_dir = manifests_dir or config.manifests_dir
    log_dir = log_dir or (config.base_output_dir / "logs")
    config_snapshot_path = config_snapshot_path or config.config_snapshot_path

    manifest_path = write_manifest(tasks, tasks_dir, manifests_dir)

    log_dir.mkdir(parents=True, exist_ok=True)

    script_content = generate_array_slurm_script(
        config=config,
        resource=resource,
        manifest_path=manifest_path,
        log_dir=log_dir,
        commit_hash=commit_hash,
        array_size=len(tasks),
        max_concurrent_override=max_concurrent_override,
        config_snapshot_path=config_snapshot_path,
        shard_repo_id=shard_repo_id,
        shard_revision=shard_revision,
    )

    with tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False,
                                     dir=str(TMP_DIR)) as f:
        f.write(script_content)
        script_path = f.name

    try:
        # Exclude VIRTUAL_ENV to avoid polluting sbatch workers with local venv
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
