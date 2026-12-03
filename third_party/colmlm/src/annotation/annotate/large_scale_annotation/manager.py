"""
Run manager for large-scale annotation via slurm job arrays.

Orchestrates task submission as job arrays, monitors progress, distributes
work across resource configurations, and supports resume after being killed.

Supports optional dataset splitting (train/val/test) and index shuffling.
When splits are configured, each split is processed sequentially with its
own output subdirectory, state file, and task directories.
"""

import random
import re
import shutil
import time
from pathlib import Path
from typing import Optional

import pyarrow.parquet as pq
from datasets import load_dataset, load_dataset_builder
from huggingface_hub import HfFileSystem
from loguru import logger
from tqdm import tqdm

from annotation.annotate.large_scale_annotation.claim import release_claim
from annotation.annotate.large_scale_annotation.config import (
    DatasetSpec,
    LargeScaleAnnotationConfig,
    SlurmResourceSpec,
)
from annotation.annotate.large_scale_annotation.slurm import (
    SlurmJobInfo,
    SlurmJobStatus,
    cancel_jobs,
    check_jobs_batch,
    get_current_commit,
    submit_job_array,
    update_array_throttle,
)
from annotation.annotate.large_scale_annotation.state import PersistentState
from annotation.annotate.large_scale_annotation.task import (
    TaskStatus,
    compute_annotator_config_hash,
    is_task_output_complete,
    split_ids_into_tasks,
    split_shards_into_tasks,
    write_task_ids_file,
    write_task_shard_file,
)
from annotation.common import add_unique_ids_to_dataset

# Cache of last throttle value set for each array (base_job_id -> throttle)
_array_throttle_cache: dict[str, int] = {}


def _parse_hf_url(url: str) -> tuple[str, str, Optional[str]]:
    """Parse an hf:// URL into (repo_id, filename, revision).

    Example:
        Input:  hf://datasets/HuggingFaceFW/fineweb-edu@87f091.../sample/100BT/000_00000.parquet
        Output: ("HuggingFaceFW/fineweb-edu", "sample/100BT/000_00000.parquet", "87f091...")
    """
    match = re.match(r'^hf://datasets/([^@/]+/[^@/]+)(?:@([^/]+))?/(.+)$', url)
    if not match:
        raise ValueError(f"Cannot parse HF URL: {url}")
    repo_id = match.group(1)
    revision = match.group(2)
    filename = match.group(3)
    return repo_id, filename, revision


def resolve_shard_repo_info(dataset: DatasetSpec) -> tuple[str, str]:
    """Resolve (repo_id, revision) for a dataset without reading parquet metadata.

    Lightweight alternative to ``_discover_shards`` when row counts aren't
    needed (used by the local consumer at startup to pass repo_id/revision
    through to the worker in shard mode).
    """
    builder = load_dataset_builder(dataset.name, dataset.subset)
    data_files = builder.config.data_files[dataset.split]
    if not data_files:
        raise ValueError(f"No data files for {dataset.name}/{dataset.subset}/{dataset.split}")
    repo_id, _, revision = _parse_hf_url(data_files[0])
    if repo_id is None or revision is None:
        raise ValueError(f"Could not resolve repo_id/revision from {data_files[0]}")
    return repo_id, revision


def _discover_shards(
        config: LargeScaleAnnotationConfig,
) -> tuple[str, str, list[tuple[str, int]]]:
    """Discover shard files and their row counts for shard-based annotation.

    Uses load_dataset_builder to get shard URLs, then reads parquet metadata
    remotely via HfFileSystem (without downloading entire files).

    Returns:
        Tuple of (repo_id, revision, shard_row_counts) where shard_row_counts is a list
        of (shard_filename, num_rows) tuples.
    """
    logger.info(f"Discovering shards for {config.dataset.name} ({config.dataset.subset})...")
    builder = load_dataset_builder(config.dataset.name, config.dataset.subset)
    data_files = builder.config.data_files[config.dataset.split]

    logger.info(f"Found {len(data_files)} shard files")

    # Parse URLs to extract repo_id, filenames, and revision
    repo_id = None
    revision = None
    shard_filenames = []

    for url in data_files:
        parsed_repo_id, filename, rev = _parse_hf_url(url)
        if repo_id is None:
            repo_id = parsed_repo_id
            revision = rev
        shard_filenames.append(filename)

    if repo_id is None:
        raise ValueError("Could not resolve repo_id from shard URLs")
    if revision is None:
        raise ValueError("Could not resolve revision from shard URLs")

    logger.info(f"Repo: {repo_id}, Revision: {revision[:12]}...")

    # Read parquet metadata remotely via HfFileSystem (no full download)
    fs = HfFileSystem()
    shard_row_counts = []
    total_rows = 0
    for i, filename in enumerate(shard_filenames):
        path = f"datasets/{repo_id}@{revision}/{filename}"
        with fs.open(path, "rb") as f:
            pf = pq.ParquetFile(f)
            num_rows = pf.metadata.num_rows
        shard_row_counts.append((filename, num_rows))
        total_rows += num_rows
        if (i + 1) % 10 == 0 or i == len(shard_filenames) - 1:
            logger.info(f"  Processed {i + 1}/{len(shard_filenames)} shards ({total_rows:,} rows so far)")

    logger.info(f"Total: {total_rows:,} rows across {len(shard_row_counts)} shards")
    return repo_id, revision, shard_row_counts


def _load_all_ids(config: LargeScaleAnnotationConfig) -> tuple[list[str], dict[str, str]]:
    """Load the dataset and return all sample IDs with a mapping back to original IDs.

    Returns:
        Tuple of (unique_ids, unique_to_original) where unique_to_original maps
        each unique ID to its corresponding original (pre-add_unique_ids) ID.
    """
    logger.info(f"Loading dataset {config.dataset.name} to get all IDs...")
    dataset = load_dataset(
        config.dataset.name,
        config.dataset.subset,
        split=config.dataset.split,
        num_proc=16,
    )
    id_col = config.dataset.id_column or "id"

    if config.dataset.add_unique_ids:
        # Capture original IDs before add_unique_ids_to_dataset overwrites the column
        original_ids = None
        if config.dataset.id_column is not None:
            original_ids = dataset.select_columns([config.dataset.id_column]).to_pandas()[config.dataset.id_column].tolist()

        dataset = add_unique_ids_to_dataset(
            dataset,
            existing_id_col=config.dataset.id_column,
            new_id_col=id_col,
        )
        all_ids = dataset.select_columns([id_col]).to_pandas()[id_col].to_list()
        if original_ids is None:
            original_ids = all_ids
        unique_to_original = dict(zip(all_ids, original_ids))
    else:
        # Use native IDs directly
        all_ids = [str(x) for x in dataset.select_columns([id_col]).to_pandas()[id_col].to_list()]
        unique_to_original = {x: x for x in all_ids}

    logger.info(f"Dataset has {len(all_ids)} samples")
    if config.dataset.max_samples is not None:
        all_ids = all_ids[:config.dataset.max_samples]
        logger.info(f"Subsampling to {len(all_ids)} samples (max_samples={config.dataset.max_samples})")
    return all_ids, unique_to_original


def _read_split_file(split_file: Path) -> set[str]:
    """Read a split file containing one ID per line."""
    with split_file.open("r") as f:
        return {line.strip() for line in f if line.strip()}


def _filter_ids_for_split(
        all_unique_ids: list[str],
        unique_to_original: dict[str, str],
        split_ids: set[str],
        ids_are_post_unique_ids: bool,
) -> list[str]:
    """Filter unique IDs to those belonging to a split.

    Args:
        all_unique_ids: All unique IDs from the dataset.
        unique_to_original: Mapping from unique ID to original (pre-add_unique_ids) ID.
        split_ids: Set of IDs from the split file.
        ids_are_post_unique_ids: If True, split_ids are unique IDs (post add_unique_ids).
            If False, split_ids are original IDs (pre add_unique_ids).
    """
    if ids_are_post_unique_ids:
        return [uid for uid in all_unique_ids if uid in split_ids]
    else:
        return [uid for uid in all_unique_ids if unique_to_original[uid] in split_ids]


def _get_resources_for_new_array(
        config: LargeScaleAnnotationConfig,
        state: PersistentState,
) -> list[tuple[SlurmResourceSpec, int]]:
    """Get resources that can accept a new job array, along with available capacity.

    A new array can be submitted when all existing arrays for a resource are
    "saturated" — i.e., have no SUBMITTED (waiting-to-run) tasks. Saturated
    arrays only consume fewer nodes over time as their RUNNING tasks complete.

    The available capacity is max_concurrent_tasks minus currently RUNNING tasks
    across all arrays for that resource.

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


def _update_dynamic_concurrency(
        state: PersistentState,
        config: LargeScaleAnnotationConfig,
) -> None:
    """Dynamically adjust SLURM array throttles to maximize worker utilization.

    When a resource has both saturated arrays (winding down) and an unsaturated
    array (still has SUBMITTED tasks), we increase the unsaturated array's
    throttle so that total concurrent tasks equals the resource's max.
    """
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

        # Unsaturated arrays can use all capacity not consumed by saturated arrays
        new_throttle = max(1, resource.max_concurrent_tasks - running_in_saturated)

        for base_job_id in unsaturated_ids:
            if _array_throttle_cache.get(base_job_id) != new_throttle:
                if update_array_throttle(base_job_id, new_throttle):
                    _array_throttle_cache[base_job_id] = new_throttle


def _demote_local_tasks(state: PersistentState, tasks_dir: Path) -> int:
    """Flip every LOCAL task back to PENDING and drop any claim files on disk.

    Used at manager startup when ``demote_local_on_startup=True`` as the
    explicit escape hatch for releasing LOCAL assignments held by a dead
    consumer. Returns the number of tasks demoted.
    """
    local_tasks = state.get_tasks_by_status(TaskStatus.LOCAL)
    for task in local_tasks:
        task_dir = tasks_dir / task.task_dir_name
        release_claim(task_dir)
        state.update_task_status(task.task_id, TaskStatus.PENDING)
    return len(local_tasks)


def _top_off_local_pool(
        state: PersistentState,
        local_pool_size: int,
) -> int:
    """Ensure at least ``local_pool_size`` tasks are assigned as LOCAL.

    Picks PENDING tasks (never retryable FAILED — failures should flow
    through slurm for retry accounting) and flips them to LOCAL.

    Returns the number of tasks newly promoted to LOCAL.

    LOCAL tasks are sticky on consumer death: once a task is LOCAL, it stays
    LOCAL until a consumer completes it or the manager is restarted with
    ``demote_local_on_startup=True``. This is intentional — it prevents a
    TOCTOU race between consumer claim writes and manager submissions.
    """
    if local_pool_size <= 0:
        return 0
    current = len(state.get_tasks_by_status(TaskStatus.LOCAL))
    needed = local_pool_size - current
    if needed <= 0:
        return 0
    pending = state.get_pending_tasks()
    promoted = pending[:needed]
    for task in promoted:
        state.update_task_status(task.task_id, TaskStatus.LOCAL)
    return len(promoted)


def _reconcile_in_flight_tasks(
        state: PersistentState,
        tasks_dir: Path,
) -> None:
    """Check slurm status of all in-flight tasks and update state accordingly.

    This is critical for resume: when the manager restarts, it needs to
    check what happened to tasks that were running/submitted when it died.

    The manager is the sole writer of manager_state.json: the local consumer
    never mutates state, so the manager infers LOCAL task outcomes entirely
    from the on-disk ``_COMPLETE`` marker. LOCAL tasks are sticky: if a
    consumer dies holding a LOCAL task, the task stays LOCAL until the
    manager is restarted with ``demote_local_on_startup=True``.
    """
    in_flight = state.get_in_flight_tasks()
    if not in_flight:
        return

    # Handle LOCAL tasks separately — they have no slurm_job_id to reconcile.
    # Single transition: _COMPLETE present -> LOCAL -> COMPLETED. LOCAL tasks
    # without _COMPLETE stay LOCAL (sticky-on-death); use demote_local_on_startup
    # at manager restart to release them.
    local_tasks = [t for t in in_flight if t.status == TaskStatus.LOCAL]
    slurm_tasks = [t for t in in_flight if t.status != TaskStatus.LOCAL]

    for task in local_tasks:
        task_dir = tasks_dir / task.task_dir_name
        if is_task_output_complete(task_dir):
            state.update_task_status(task.task_id, TaskStatus.COMPLETED)
            release_claim(task_dir)

    job_ids = [t.slurm_job_id for t in slurm_tasks if t.slurm_job_id]
    if not job_ids:
        return

    job_infos = check_jobs_batch(job_ids)

    for task in slurm_tasks:
        if not task.slurm_job_id:
            continue

        info = job_infos.get(task.slurm_job_id, SlurmJobInfo())
        task_dir = tasks_dir / task.task_dir_name

        if info.status == SlurmJobStatus.COMPLETED:
            # Verify the output is actually complete
            if is_task_output_complete(task_dir):
                state.update_task_status(task.task_id, TaskStatus.COMPLETED)
            else:
                # Job completed but output missing - treat as failed
                state.update_task_status(
                    task.task_id, TaskStatus.FAILED,
                    error_message=f"Slurm job completed but output incomplete (node={info.node}, exit={info.exit_code})",
                )

        elif info.status == SlurmJobStatus.PREEMPTED:
            state.update_task_status(
                task.task_id, TaskStatus.PREEMPTED,
            )

        elif info.status in (
                SlurmJobStatus.FAILED,
                SlurmJobStatus.CANCELLED,
                SlurmJobStatus.TIMEOUT,
                SlurmJobStatus.NODE_FAIL,
                SlurmJobStatus.OUT_OF_MEMORY,
        ):
            state.update_task_status(
                task.task_id, TaskStatus.FAILED,
                error_message=f"Slurm job {info.status} (node={info.node}, exit={info.exit_code})",
            )

        elif info.status == SlurmJobStatus.RUNNING:
            if task.status != TaskStatus.RUNNING:
                state.update_task_status(task.task_id, TaskStatus.RUNNING)

        elif info.status == SlurmJobStatus.PENDING:
            if task.status != TaskStatus.SUBMITTED:
                state.update_task_status(task.task_id, TaskStatus.SUBMITTED)

        # UNKNOWN status: leave as-is, will be checked again next poll


def _format_progress(state: PersistentState, max_retry_count: int, label: str = "") -> str:
    """Format a summary string for the progress bar."""
    s = state.summary
    parts = []
    total = s.get("total", 0)
    completed = s.get("completed", 0)
    running = s.get("running", 0)
    submitted = s.get("submitted", 0)
    pending = s.get("pending", 0)
    parts.append(f"✓{completed}")
    parts.append(f"▶{running}")
    parts.append(f"⏳{submitted}")
    parts.append(f"○{pending}")
    local = s.get("local", 0)
    if local:
        parts.append(f"L{local}")
    preempted = s.get("preempted", 0)
    if preempted:
        parts.append(f"⟲{preempted}")
    # Split failed into retryable vs final
    failed_tasks = state.get_tasks_by_status(TaskStatus.FAILED)
    retryable = sum(1 for t in failed_tasks if t.retry_count <= max_retry_count)
    final_failed = len(failed_tasks) - retryable
    if retryable:
        parts.append(f"⚠{retryable}")  # retryable failures
    if final_failed:
        parts.append(f"✗{final_failed}")  # permanent failures
    prefix = f"[{label} | {total} tasks] " if label else f"[{total} tasks] "
    return prefix + " | ".join(parts)


def _run_manager_loop(
        config: LargeScaleAnnotationConfig,
        base_output_dir: Path,
        commit_hash: str,
        all_ids: Optional[list[str]] = None,
        shard_row_counts: Optional[list[tuple[str, int]]] = None,
        split_name: Optional[str] = None,
        shard_repo_id: Optional[str] = None,
        shard_revision: Optional[str] = None,
) -> None:
    """Core manager loop for a set of tasks.

    This is the inner function that handles state management, slurm submission,
    and progress tracking. It builds tasks internally after the annotator config
    snapshot is created, ensuring the annotator_config_hash is computed from the
    snapshot (matching the current behavior on resume runs).

    Exactly one of all_ids or shard_row_counts must be provided:
    - all_ids: for non-shard mode (IDs are split via split_ids_into_tasks)
    - shard_row_counts: for shard mode (rows are split via split_shards_into_tasks)

    Args:
        config: The full annotation config.
        base_output_dir: Output directory for this run.
        commit_hash: Git commit hash to use.
        all_ids: Pre-filtered list of sample IDs (non-shard mode).
        shard_row_counts: List of (shard_filename, num_rows) tuples (shard mode).
        split_name: Optional split name for logging/display.
        shard_repo_id: Resolved repo_id from shard discovery (shard mode only).
        shard_revision: Resolved revision from shard discovery (shard mode only).
    """
    # Validate that exactly one of all_ids or shard_row_counts is provided
    if all_ids is None and shard_row_counts is None:
        raise ValueError("Either all_ids or shard_row_counts must be provided")
    if all_ids is not None and shard_row_counts is not None:
        raise ValueError("Cannot provide both all_ids and shard_row_counts")

    # Derive paths from base_output_dir
    tasks_dir = base_output_dir / "tasks"
    state_file = base_output_dir / "manager_state.json"
    config_snapshot_path = base_output_dir / "annotator_config.yaml"
    manifests_dir = base_output_dir / "manifests"
    log_dir = base_output_dir / "logs"

    label = split_name or ""

    # Setup directories
    base_output_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot the annotator config
    if not config_snapshot_path.exists():
        shutil.copy2(config.annotator_config_path, config_snapshot_path)
        logger.info(f"Annotator config snapshot saved to {config_snapshot_path}")
    else:
        logger.info(f"Using existing annotator config snapshot at {config_snapshot_path}")

    # Compute annotator config hash
    annotator_config_hash = compute_annotator_config_hash(config_snapshot_path)

    # Build tasks from input
    if shard_row_counts is not None:
        tasks = split_shards_into_tasks(
            shard_row_counts, config.ids_per_task, annotator_config_hash,
            max_samples=config.dataset.max_samples,
        )
    else:
        tasks = split_ids_into_tasks(all_ids, config.ids_per_task, annotator_config_hash)

    # Load persistent state
    state = PersistentState(state_file)

    # Register tasks (only adds new ones, preserves existing state for resume)
    state.set_tasks(tasks)

    # Check for tasks that were completed on disk but not in state
    # (e.g. if state was lost but outputs exist)
    for task in state.get_tasks_by_status(TaskStatus.PENDING):
        task_dir = tasks_dir / task.task_dir_name
        if is_task_output_complete(task_dir):
            state.update_task_status(task.task_id, TaskStatus.COMPLETED)
            logger.info(f"Task {task.task_id} already has complete output on disk")

    # Prepare task directories (write task files for all tasks)
    for task in tasks:
        task_dir = tasks_dir / task.task_dir_name
        if config.shard_mode:
            task_file = task_dir / "task_shard.json"
            if not task_file.exists():
                write_task_shard_file(task, task_dir)
        else:
            task_file = task_dir / "task_ids.json"
            if not task_file.exists():
                write_task_ids_file(task, task_dir)

    # Optional escape hatch: flip every LOCAL task back to PENDING. Used when
    # a local consumer died while holding LOCAL tasks (which are sticky by
    # design — see the pool top-off block below).
    if config.demote_local_on_startup:
        demoted = _demote_local_tasks(state, tasks_dir)
        if demoted:
            logger.info(f"Demoted {demoted} LOCAL task(s) back to PENDING on startup")

    # Reconcile any in-flight tasks from a previous run
    _reconcile_in_flight_tasks(state, tasks_dir)

    logger.info(f"State summary: {state.summary}")

    # Main loop
    desc = f"Annotation progress ({split_name})" if split_name else "Annotation progress"
    pbar = tqdm(total=len(tasks), desc=desc, unit="task")
    pbar.n = len(state.get_tasks_by_status(TaskStatus.COMPLETED))
    pbar.set_postfix_str(_format_progress(state, config.max_retry_count, label))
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
            _reconcile_in_flight_tasks(state, tasks_dir)

            # Dynamically adjust array throttles for optimal utilization
            _update_dynamic_concurrency(state, config)

            # Top off the LOCAL pool for the local consumer. LOCAL tasks are
            # sticky on consumer death: once assigned, a task only leaves LOCAL
            # by being completed (observed via _COMPLETE) or by an explicit
            # restart with demote_local_on_startup=True. This is deliberate —
            # it eliminates a TOCTOU race between consumer claim writes and
            # manager submissions.
            _top_off_local_pool(state, config.local_pool_size)

            # Try to submit new job arrays for resources with available capacity.
            # LOCAL tasks are never included here; the manager never submits a
            # LOCAL task to slurm, so the consumer can safely work on any LOCAL.
            submittable = state.get_pending_tasks() + state.get_retryable_tasks(config.max_retry_count)

            # Filter out tasks already complete on disk
            filtered_submittable = []
            for task in submittable:
                task_dir = tasks_dir / task.task_dir_name
                if is_task_output_complete(task_dir):
                    state.update_task_status(task.task_id, TaskStatus.COMPLETED)
                else:
                    if task.status == TaskStatus.FAILED:
                        pass
                    filtered_submittable.append(task)
            submittable = filtered_submittable

            if submittable:
                resources_with_capacity = _get_resources_for_new_array(config, state)
                if resources_with_capacity:
                    task_idx = 0
                    for resource, capacity in resources_with_capacity:
                        if task_idx >= len(submittable):
                            break

                        batch = submittable[task_idx: task_idx + resource.max_array_size]
                        task_idx += len(batch)

                        base_job_id = submit_job_array(
                            batch, config, resource, commit_hash,
                            max_concurrent_override=capacity,
                            tasks_dir=tasks_dir,
                            manifests_dir=manifests_dir,
                            log_dir=log_dir,
                            config_snapshot_path=config_snapshot_path,
                            shard_repo_id=shard_repo_id,
                            shard_revision=shard_revision,
                        )
                        if base_job_id:
                            _array_throttle_cache[base_job_id] = capacity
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
            pbar.set_postfix_str(_format_progress(state, config.max_retry_count, label))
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
    header = f"ANNOTATION COMPLETE ({split_name})" if split_name else "LARGE-SCALE ANNOTATION COMPLETE"
    logger.info(header)
    logger.info(f"Completed: {len(completed)}/{len(tasks)} tasks")
    if failed_final:
        logger.warning(f"Permanently failed: {len(failed_final)} tasks")
        for t in failed_final:
            logger.warning(f"  {t.task_id}: {t.error_message}")
    logger.info(f"Output directory: {tasks_dir}")
    logger.info("=" * 60)


def run_manager(config: LargeScaleAnnotationConfig) -> None:
    """Main entry point for the annotation manager.

    Handles dataset loading, optional splitting into train/val/test subsets,
    optional shuffling, and delegates to _run_manager_loop for each subset.

    When split_config is set, each split is processed sequentially with its
    own output subdirectory under base_output_dir/<split_name>/.
    """
    # Resolve commit once for all splits
    commit_hash = config.commit
    if commit_hash is None:
        commit_hash = get_current_commit()
        if commit_hash is None:
            raise RuntimeError("Could not determine current git commit. Specify 'commit' in config.")
    logger.info(f"Using commit: {commit_hash[:12]}")

    if config.shard_mode:
        # Shard-based mode: discover shards, pass row counts to manager loop.
        # Task creation and annotator_config_hash computation happen inside
        # _run_manager_loop after the config snapshot is created.
        repo_id, revision, shard_row_counts = _discover_shards(config)

        _run_manager_loop(
            config, config.base_output_dir, commit_hash,
            shard_row_counts=shard_row_counts,
            shard_repo_id=repo_id,
            shard_revision=revision,
        )
    else:
        # Existing full-dataset mode
        all_ids, unique_to_original = _load_all_ids(config)

        if config.split_config is not None:
            # Process each split
            split_files = config.split_config.split_files
            logger.info(f"Processing {len(split_files)} splits: {list(split_files.keys())}")

            for split_name, split_file in split_files.items():
                logger.info(f"--- Preparing split: {split_name} ---")
                split_file_ids = _read_split_file(split_file)
                logger.info(f"Split file '{split_file}' contains {len(split_file_ids)} IDs")

                split_ids = _filter_ids_for_split(
                    all_ids, unique_to_original, split_file_ids,
                    config.split_config.ids_are_post_unique_ids,
                )
                logger.info(f"Split '{split_name}': {len(split_ids)} IDs matched")

                if not split_ids:
                    logger.warning(f"Split '{split_name}' has no matching IDs, skipping")
                    continue

                if config.shuffle_before_sharding:
                    rng = random.Random(config.shuffle_seed)
                    rng.shuffle(split_ids)
                    logger.info(f"Shuffled {len(split_ids)} IDs for split '{split_name}' (seed={config.shuffle_seed})")

                split_output_dir = config.base_output_dir / split_name
                try:
                    _run_manager_loop(
                        config, split_output_dir, commit_hash,
                        all_ids=split_ids, split_name=split_name,
                    )
                except KeyboardInterrupt:
                    logger.info("Manager interrupted during split processing.")
                    return
        else:
            # No splits -- process all IDs together
            if config.shuffle_before_sharding:
                rng = random.Random(config.shuffle_seed)
                rng.shuffle(all_ids)
                logger.info(f"Shuffled {len(all_ids)} IDs (seed={config.shuffle_seed})")

            _run_manager_loop(
                config, config.base_output_dir, commit_hash,
                all_ids=all_ids,
            )
