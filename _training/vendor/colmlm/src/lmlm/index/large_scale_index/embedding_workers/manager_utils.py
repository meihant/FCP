"""Shared orchestration helpers for Slurm job-array managers.

Both the embedding manager and the index-build manager follow the
same orchestration pattern (discover tasks -> submit arrays -> poll -> retry).
This module contains the common helpers so that each manager only needs to
supply the domain-specific pieces (submit function, output-dir mapping, etc.).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Protocol

from loguru import logger
from tqdm import tqdm

from lmlm.index.large_scale_index.embedding_workers.config import SlurmResourceSpec
from lmlm.index.large_scale_index.embedding_workers.slurm import (
    SlurmJobStatus,
    cancel_jobs,
    check_jobs_batch,
    get_current_commit,
    update_array_throttle,
)
from lmlm.index.large_scale_index.embedding_workers.state import PersistentState
from lmlm.index.large_scale_index.embedding_workers.task import (
    Task,
    TaskStatus,
    create_tasks_from_dirs,
    discover_annotation_dirs,
    is_task_complete,
)


class ManagerConfig(Protocol):
    """Structural interface shared by all manager config dataclasses."""
    annotations_base_dir: Path
    output_base_dir: Path
    slurm_resources: dict[str, SlurmResourceSpec]
    commit: str | None
    poll_interval_seconds: int
    max_retry_count: int

    @property
    def state_file(self) -> Path: ...


# Type alias for the submit function each manager provides.
SubmitFn = Callable[
    [list[Task], SlurmResourceSpec, str, int | None],
    str | None,
]

# Type alias for the output-dir resolver each manager provides.
OutputDirFn = Callable[[Path, str], Path]


def get_resources_for_new_array(
        config: ManagerConfig,
        state: PersistentState,
) -> list[tuple[SlurmResourceSpec, int]]:
    """Get resources that can accept a new job array, along with available capacity.

    A new array can be submitted when all existing arrays for a resource are
    "saturated" -- i.e., have no SUBMITTED (waiting-to-run) tasks.

    Returns:
        List of (resource, available_capacity) tuples.
    """
    result = []
    for resource in config.slurm_resources.values():
        if not state.all_arrays_saturated_for_resource(resource.resource_key):
            continue
        running = state.get_running_count_for_resource(resource.resource_key)
        remaining = resource.max_concurrent_tasks - running
        if remaining > 0:
            result.append((resource, remaining))
    return result


def update_dynamic_concurrency(
        state: PersistentState,
        config: ManagerConfig,
        throttle_cache: dict[str, int],
) -> None:
    """Dynamically adjust SLURM array throttles to maximize worker utilization."""
    for resource in config.slurm_resources.values():
        unsaturated_ids = state.get_unsaturated_base_job_ids_for_resource(
            resource.resource_key
        )
        if not unsaturated_ids:
            continue

        running_total = state.get_running_count_for_resource(resource.resource_key)
        running_in_unsaturated = state.get_running_count_in_arrays(
            unsaturated_ids, resource.resource_key
        )
        running_in_saturated = running_total - running_in_unsaturated

        new_throttle = max(1, resource.max_concurrent_tasks - running_in_saturated)

        for base_job_id in unsaturated_ids:
            if throttle_cache.get(base_job_id) != new_throttle:
                if update_array_throttle(base_job_id, new_throttle):
                    throttle_cache[base_job_id] = new_throttle


def reconcile_in_flight_tasks(
        state: PersistentState,
        config: ManagerConfig,
        get_output_dir: OutputDirFn,
) -> None:
    """Check slurm status of all in-flight tasks and update state accordingly."""
    in_flight = state.get_in_flight_tasks()
    if not in_flight:
        return

    job_ids = [t.slurm_job_id for t in in_flight if t.slurm_job_id]
    if not job_ids:
        return

    statuses = check_jobs_batch(job_ids)

    for task in in_flight:
        if not task.slurm_job_id:
            continue

        slurm_status = statuses.get(task.slurm_job_id, SlurmJobStatus.UNKNOWN)
        output_dir = get_output_dir(config.output_base_dir, task.relative_path)

        if slurm_status == SlurmJobStatus.COMPLETED:
            if is_task_complete(output_dir):
                state.update_task_status(task.task_id, TaskStatus.COMPLETED)
            else:
                state.update_task_status(
                    task.task_id, TaskStatus.FAILED,
                    error_message="Slurm job completed but output incomplete",
                )

        elif slurm_status == SlurmJobStatus.PREEMPTED:
            state.update_task_status(task.task_id, TaskStatus.PREEMPTED)

        elif slurm_status in (
                SlurmJobStatus.FAILED,
                SlurmJobStatus.CANCELLED,
                SlurmJobStatus.TIMEOUT,
                SlurmJobStatus.NODE_FAIL,
                SlurmJobStatus.OUT_OF_MEMORY,
        ):
            state.update_task_status(
                task.task_id, TaskStatus.FAILED,
                error_message=f"Slurm job {slurm_status}",
            )

        elif slurm_status == SlurmJobStatus.RUNNING:
            if task.status != TaskStatus.RUNNING:
                state.update_task_status(task.task_id, TaskStatus.RUNNING)

        elif slurm_status == SlurmJobStatus.PENDING:
            if task.status != TaskStatus.SUBMITTED:
                state.update_task_status(task.task_id, TaskStatus.SUBMITTED)

        # UNKNOWN status: leave as-is, will be checked again next poll


def format_progress(state: PersistentState, max_retry_count: int) -> str:
    """Format a summary string for the progress bar."""
    s = state.summary
    parts = []
    completed = s.get("completed", 0)
    running = s.get("running", 0)
    submitted = s.get("submitted", 0)
    pending = s.get("pending", 0)
    parts.append(f"done:{completed}")
    parts.append(f"run:{running}")
    parts.append(f"wait:{submitted}")
    parts.append(f"todo:{pending}")
    preempted = s.get("preempted", 0)
    if preempted:
        parts.append(f"preempt:{preempted}")
    failed_tasks = state.get_tasks_by_status(TaskStatus.FAILED)
    retryable = sum(1 for t in failed_tasks if t.retry_count <= max_retry_count)
    final_failed = len(failed_tasks) - retryable
    if retryable:
        parts.append(f"retry:{retryable}")
    if final_failed:
        parts.append(f"fail:{final_failed}")
    total = s.get("total", 0)
    return f"[{total} tasks] " + " | ".join(parts)


def run_manager_loop(
        config: ManagerConfig,
        *,
        submit_fn: SubmitFn,
        get_output_dir: OutputDirFn,
        progress_desc: str,
        completion_banner: str,
        discover_tasks: Callable[[ManagerConfig], list[Task]] | None = None,
) -> None:
    """Generic manager loop shared by all Slurm-based distributed managers.

    Args:
        config: Manager configuration (must satisfy ManagerConfig protocol).
        submit_fn: Callable(tasks, resource, commit_hash, max_concurrent_override)
            that submits a job array and returns the base job ID (or None on failure).
        get_output_dir: Callable(output_base_dir, relative_path) that returns the
            output directory for a task.
        progress_desc: Description string for the tqdm progress bar.
        completion_banner: Banner text for the final log message.
        discover_tasks: Optional callable returning the task list for a custom
            discovery strategy. When ``None`` (default), the loop falls back to
            ``discover_annotation_dirs`` + ``create_tasks_from_dirs``, as used
            by the embedding and index-build managers. When provided
            (for example by ``index_build_workers``),
            the loop uses its result and skips the annotation-directory
            discovery entirely.
    """
    # Cache of last throttle value set for each array (base_job_id -> throttle)
    throttle_cache: dict[str, int] = {}

    # Resolve commit
    commit_hash = config.commit
    if commit_hash is None:
        commit_hash = get_current_commit()
        if commit_hash is None:
            raise RuntimeError("Could not determine current git commit. Specify 'commit' in config.")
    logger.info(f"Using commit: {commit_hash[:12]}")

    # Discover tasks
    if discover_tasks is not None:
        tasks = discover_tasks(config)
    else:
        logger.info(f"Discovering annotation directories under {config.annotations_base_dir}")
        annotation_dirs = discover_annotation_dirs(config.annotations_base_dir)
        if not annotation_dirs:
            logger.warning("No annotation directories found!")
            return
        logger.info(f"Found {len(annotation_dirs)} annotation directories")
        tasks = create_tasks_from_dirs(annotation_dirs)

    if not tasks:
        logger.warning("No tasks to run!")
        return

    # Load persistent state
    state = PersistentState(config.state_file)

    # Register tasks (only adds new ones, preserves existing state for resume)
    state.set_tasks(tasks)

    # Check for tasks that were completed on disk but not in state
    for task in state.get_tasks_by_status(TaskStatus.PENDING):
        output_dir = get_output_dir(config.output_base_dir, task.relative_path)
        if is_task_complete(output_dir):
            state.update_task_status(task.task_id, TaskStatus.COMPLETED)
            logger.info(f"Task {task.task_id} already has complete output on disk")

    # Reconcile any in-flight tasks from a previous run
    reconcile_in_flight_tasks(state, config, get_output_dir)

    logger.info(f"State summary: {state.summary}")

    # Main loop
    pbar = tqdm(total=len(tasks), desc=progress_desc, unit="task")
    pbar.n = len(state.get_tasks_by_status(TaskStatus.COMPLETED))
    pbar.set_postfix_str(format_progress(state, config.max_retry_count))
    pbar.refresh()

    try:
        while True:
            # Check if all tasks are done
            completed = state.get_tasks_by_status(TaskStatus.COMPLETED)
            failed_final = [
                t for t in state.get_tasks_by_status(TaskStatus.FAILED)
                if t.retry_count > config.max_retry_count
            ]
            pending = state.get_pending_tasks()
            retryable = state.get_retryable_tasks(config.max_retry_count)
            in_flight = state.get_in_flight_tasks()

            if len(completed) + len(failed_final) == len(tasks):
                break

            if not pending and not retryable and not in_flight:
                break

            # Reconcile in-flight tasks
            reconcile_in_flight_tasks(state, config, get_output_dir)

            # Dynamically adjust array throttles
            update_dynamic_concurrency(state, config, throttle_cache)

            # Try to submit new job arrays
            submittable = state.get_pending_tasks() + state.get_retryable_tasks(config.max_retry_count)

            # Filter out tasks already complete on disk
            filtered_submittable = []
            for task in submittable:
                output_dir = get_output_dir(config.output_base_dir, task.relative_path)
                if is_task_complete(output_dir):
                    state.update_task_status(task.task_id, TaskStatus.COMPLETED)
                else:
                    filtered_submittable.append(task)
            submittable = filtered_submittable

            if submittable:
                resources_with_capacity = get_resources_for_new_array(config, state)
                if resources_with_capacity:
                    task_idx = 0
                    for resource, capacity in resources_with_capacity:
                        if task_idx >= len(submittable):
                            break

                        batch = submittable[task_idx: task_idx + resource.max_array_size]
                        task_idx += len(batch)

                        base_job_id = submit_fn(
                            batch, resource, commit_hash, capacity,
                        )
                        if base_job_id:
                            throttle_cache[base_job_id] = capacity
                            for idx, task in enumerate(batch):
                                state.update_task_status(
                                    task.task_id,
                                    TaskStatus.SUBMITTED,
                                    slurm_job_id=f"{base_job_id}_{idx}",
                                    resource_key=resource.resource_key,
                                )
                        else:
                            for task in batch:
                                state.update_task_status(
                                    task.task_id, TaskStatus.FAILED,
                                    error_message="Failed to submit job array",
                                )

            # Update progress bar
            pbar.n = len(state.get_tasks_by_status(TaskStatus.COMPLETED))
            pbar.set_postfix_str(format_progress(state, config.max_retry_count))
            pbar.refresh()

            # Sleep before next poll
            time.sleep(config.poll_interval_seconds)

    except KeyboardInterrupt:
        logger.warning("\nKeyboard interrupt received. Cancelling all running/pending slurm jobs...")
        in_flight = state.get_in_flight_tasks()
        job_ids_to_cancel = [t.slurm_job_id for t in in_flight if t.slurm_job_id]
        cancel_jobs(job_ids_to_cancel)

        state.update_tasks_status_batch(
            [task.task_id for task in in_flight],
            TaskStatus.PENDING,
        )
        pbar.close()
        logger.info("All jobs cancelled. Re-run the manager to resume.")
        raise

    pbar.close()

    # Final summary
    completed = state.get_tasks_by_status(TaskStatus.COMPLETED)
    failed_final = [
        t for t in state.get_tasks_by_status(TaskStatus.FAILED)
        if t.retry_count > config.max_retry_count
    ]

    logger.info("=" * 60)
    logger.info(completion_banner)
    logger.info(f"Completed: {len(completed)}/{len(tasks)} tasks")
    if failed_final:
        logger.warning(f"Permanently failed: {len(failed_final)} tasks")
        for t in failed_final:
            logger.warning(f"  {t.task_id} ({t.relative_path}): {t.error_message}")
    logger.info(f"Output directory: {config.output_base_dir}")
    logger.info("=" * 60)
