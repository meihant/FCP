"""Slurm utilities for distributed FAISS index-build job submission."""

import json
import os
import subprocess
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

import pyrallis
from loguru import logger

from consts import TMP_DIR
from lmlm.index.large_scale_index.embedding_workers.config import SlurmResourceSpec
from lmlm.index.large_scale_index.embedding_workers.task import Task
from lmlm.index.large_scale_index.index_build_workers.config import (
    IndexBuildWorkerConfig,
    IndexBuildWorkersManagerConfig,
)
from lmlm.index.large_scale_index.index_build_workers.task import get_output_dir_for_task


def write_manifest(
        tasks: list[Task],
        super_shard_groups: dict[str, list[Path]],
        config: IndexBuildWorkersManagerConfig,
        manifest_dir: Path,
) -> Path:
    """Write a job-array manifest mapping array indices to task info.

    Each per-task entry carries ``super_shard_dirs: list[str]`` and a
    ``config_path`` pointing at the per-task pyrallis YAML written by
    ``write_per_task_worker_configs``.

    Note: only ``config_path`` is consumed by the worker; all other fields
    (``super_shard_dirs``, ``output_dir``, ``task_id``, ``task_hash``,
    ``relative_path``) are surfaced by the generated SLURM script in its
    job-start banner for human-readable logs and forensics only.
    """
    manifest_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "tasks": [
            {
                "array_index": i,
                "task_id": task.task_id,
                "task_hash": task.task_hash,
                "relative_path": task.relative_path,
                "super_shard_dirs": [str(p) for p in super_shard_groups[task.task_id]],
                "output_dir": str(
                    get_output_dir_for_task(config.output_base_dir, task.relative_path)
                ),
                "config_path": str(config.per_task_config_dir / f"{task.task_id}.yaml"),
            }
            for i, task in enumerate(tasks)
        ],
    }

    manifest_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    manifest_path = manifest_dir / f"manifest_{manifest_id}.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    return manifest_path


def write_per_task_worker_configs(
        tasks: list[Task],
        super_shard_groups: dict[str, list[Path]],
        config: IndexBuildWorkersManagerConfig,
) -> None:
    """Write one ``IndexBuildWorkerConfig`` YAML per task.

    Each YAML lives at ``config.per_task_config_dir / f"{task_id}.yaml"`` and
    is passed to the worker as ``--config_path=...``. This avoids list-of-Path
    CLI complexity (pyrallis dot-notation for ``list[Path]`` is fragile).
    """
    config.per_task_config_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        worker_cfg = IndexBuildWorkerConfig(
            trained_index_dir=config.trained_index_dir,
            super_shard_dirs=list(super_shard_groups[task.task_id]),
            output_dir=get_output_dir_for_task(config.output_base_dir, task.relative_path),
            add_on_gpu=config.add_on_gpu,
            use_flat_ivf_build=config.use_flat_ivf_build,
            gpu_ids=config.gpu_ids,
            use_float16=config.use_float16,
            use_cuvs=config.use_cuvs,
            num_loading_threads=config.num_loading_threads,
            min_vectors_per_add=config.min_vectors_per_add,
            matryoshka_embeddings=config.matryoshka_embeddings,
        )
        yaml_path = config.per_task_config_dir / f"{task.task_id}.yaml"
        with yaml_path.open("w") as f:
            pyrallis.dump(worker_cfg, f)


def generate_array_slurm_script(
        config: IndexBuildWorkersManagerConfig,
        resource: SlurmResourceSpec,
        manifest_path: Path,
        log_dir: Path,
        commit_hash: str,
        array_size: int,
        max_concurrent_override: int | None = None,
) -> str:
    """Generate a slurm job array script for index-build tasks.

    The worker is invoked with a single ``--config_path=...`` argument
    pointing at the per-task YAML written by ``write_per_task_worker_configs``.
    """
    worker_script = "src/lmlm/index/large_scale_index/index_build_workers/worker.py"

    partition_str = ",".join(resource.partitions)
    constraint_str = "|".join(resource.gpu_types)
    max_index = array_size - 1
    max_concurrent = (
        max_concurrent_override
        if max_concurrent_override is not None
        else resource.max_concurrent_tasks
    )

    script = f'''#!/bin/bash -l
#SBATCH --job-name=index_build_array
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
# Auto-generated Distributed Index-Build Job Array Script
# Generated: {datetime.now().isoformat()}
# Array size: {array_size}, max concurrent: {max_concurrent}
# ==============================================================================

set -e

MANIFEST_FILE="{manifest_path}"
COMMIT_HASH="{commit_hash}"
REPO_URL="{config.repo_url}"

# --- Read per-task info from manifest ---
CONFIG_PATH=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['config_path'])")
OUTPUT_DIR=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['output_dir'])")
TASK_ID=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['task_id'])")
TASK_HASH=$(python3 -c "import json; print(json.load(open('${{MANIFEST_FILE}}'))['tasks'][${{SLURM_ARRAY_TASK_ID}}]['task_hash'])")

echo "=============================================="
echo "SLURM Array Job ID: ${{SLURM_ARRAY_JOB_ID}}"
echo "SLURM Array Task ID: ${{SLURM_ARRAY_TASK_ID}}"
echo "Task: ${{TASK_ID}} (hash: ${{TASK_HASH}})"
echo "Config path: ${{CONFIG_PATH}}"
echo "Output dir: ${{OUTPUT_DIR}}"
echo "Node: ${{SLURMD_NODENAME}}"
echo "Commit: ${{COMMIT_HASH}}"
echo "=============================================="

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RANDOM_HASH=$(openssl rand -hex 4)
JOB_WORKSPACE="/scratch/${{USER}}/idxbuild_${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}_${{TIMESTAMP}}_${{RANDOM_HASH}}"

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
export TORCHINDUCTOR_CACHE_DIR="${{JOB_WORKSPACE}}/torch_inductor_cache"

echo "Syncing Python environment with uv..."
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

# --- CUDA sanity check (skipped if no GPU was requested) ---
if [ "{resource.num_gpus}" -gt 0 ]; then
    uv run python -c "import torch; [torch.cuda.set_device(i) for i in range(torch.cuda.device_count())]; print(f'CUDA OK: {{torch.cuda.device_count()}} device(s)')" 2>&1 || {{
        echo "ERROR: CUDA devices on ${{SLURMD_NODENAME}} are not accessible. Exiting."
        exit 1
    }}
fi

echo "Starting index-build worker for task ${{TASK_ID}}..."
echo "Command: uv run ${{JOB_WORKSPACE}}/repo/{worker_script} --config_path=${{CONFIG_PATH}}"
echo "=============================================="
uv run "${{JOB_WORKSPACE}}/repo/{worker_script}" \\
    "--config_path=${{CONFIG_PATH}}"
echo "=============================================="
echo "Index-build worker completed successfully!"
'''
    return script


def submit_job_array(
        config: IndexBuildWorkersManagerConfig,
        super_shard_groups: dict[str, list[Path]],
        tasks: list[Task],
        resource: SlurmResourceSpec,
        commit_hash: str,
        max_concurrent_override: int | None = None,
) -> str | None:
    """Submit a slurm job array for distributed index-build tasks.

    The parameter order is deliberate: ``config`` and ``super_shard_groups``
    come first so the manager can use ``functools.partial`` to bind them and
    obtain a callable matching the ``SubmitFn`` signature expected by
    ``run_manager_loop`` (``tasks, resource, commit_hash, max_concurrent_override``).

    Returns the base array job ID if successful, ``None`` otherwise.
    """
    manifest_path = write_manifest(
        tasks, super_shard_groups, config, config.manifests_dir,
    )
    write_per_task_worker_configs(tasks, super_shard_groups, config)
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

    with tempfile.NamedTemporaryFile(
            mode="w", suffix=".sh", delete=False, dir=str(TMP_DIR),
    ) as f:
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
                max_concurrent_override
                if max_concurrent_override is not None
                else resource.max_concurrent_tasks
            )
            logger.info(
                f"Submitted index-build array {base_job_id} with {len(tasks)} tasks "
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
