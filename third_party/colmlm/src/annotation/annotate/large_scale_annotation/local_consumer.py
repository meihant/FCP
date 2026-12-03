#!/usr/bin/env python
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "datasets",
#   "huggingface_hub",
#   "loguru",
#   "pyarrow",
#   "pyrallis",
#   "tqdm",
# ]
# ///
"""
Local multi-GPU consumer for large-scale annotation tasks.

The manager pre-assigns tasks as LOCAL via ``local_pool_size``. This consumer
only works on LOCAL tasks; the manager never submits LOCAL tasks to slurm, so
there is no cross-process race. Claim files serialize work among the
consumer's GPU threads and provide liveness.

The manager is the sole writer of manager_state.json. This consumer never
mutates the state file: the manager flips LOCAL->COMPLETED on seeing the
``_COMPLETE`` marker during reconcile, and LOCAL tasks are sticky-on-death
(release them via ``demote_local_on_startup`` when restarting the manager).

Usage:
    uv run src/annotation/annotate/large_scale_annotation/local_consumer.py \\
        --config_path <config.yaml>
"""

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import pyrallis
from loguru import logger

from annotation.annotate.large_scale_annotation.claim import (
    has_fresh_claim,
    refresh_heartbeat,
    release_claim,
    try_claim_task,
)
from annotation.annotate.large_scale_annotation.config import LargeScaleAnnotationConfig
from annotation.annotate.large_scale_annotation.manager import resolve_shard_repo_info
from annotation.annotate.large_scale_annotation.state import PersistentState
from annotation.annotate.large_scale_annotation.task import (
    Task,
    TaskStatus,
    is_task_output_complete,
)
from consts import TMP_DIR


REPO_ROOT = Path(__file__).parent.parent.parent.parent.parent
WORKER_SCRIPT = REPO_ROOT / "src/annotation/annotate/large_scale_annotation/worker.py"

# Claim files are intra-consumer coordination only: they prevent two of
# our own GPU threads from picking the same LOCAL task and provide a liveness
# signal (heartbeat). The manager does not read claim files for status
# transitions.
# This lock serializes the reload+scan+claim critical section across GPU
# worker threads so two threads don't both read the state file and try to
# claim the same task.
_CLAIM_LOCK = threading.Lock()


@dataclass(kw_only=True)
class LocalConsumerConfig:
    """Configuration for the local multi-GPU consumer.

    The consumer inherits all dataset/annotator/output fields from the manager's
    own YAML config; only the fields below are consumer-specific.
    """
    manager_config_path: Path
    """Path to the same YAML config the manager uses (LargeScaleAnnotationConfig).
    All dataset/annotator/output fields are inherited from this config."""
    override_save_every_n: Optional[int] = None

    num_gpus: int
    gpu_ids: Optional[list[int]] = None
    heartbeat_interval_seconds: float = 30
    poll_interval_seconds: float = 10
    stale_claim_age_seconds: float = 300

    def __post_init__(self):
        if self.num_gpus <= 0:
            raise ValueError("num_gpus must be > 0")
        if self.gpu_ids is not None and len(self.gpu_ids) != self.num_gpus:
            raise ValueError(
                f"gpu_ids has {len(self.gpu_ids)} entries but num_gpus={self.num_gpus}"
            )


@dataclass
class _ConsumerState:
    """Shared in-memory coordination state across worker threads.

    Note: ``PersistentState`` is intentionally not held here — each task-pick
    reloads state from disk so the consumer sees manager updates (new tasks,
    status flips) without requiring a restart.
    """
    shutdown: threading.Event
    cache_workspace: Path
    """Consumer-scoped root for per-GPU torch/vLLM/flashinfer caches.
    Mirrors slurm.py's $JOB_WORKSPACE isolation so concurrent GPU workers
    don't corrupt each other's JIT caches (cudaErrorIllegalInstruction /
    cudaErrorIllegalAddress in vLLM) and so stale absolute paths cached by
    other runs (e.g. ephemeral SLURM worktrees) don't poison this run."""
    held_tasks: dict[int, Path] = field(default_factory=dict)
    """Map of gpu_id -> task_dir Path currently held by that worker's thread."""
    held_tasks_lock: threading.Lock = field(default_factory=threading.Lock)
    subprocesses: dict[int, subprocess.Popen] = field(default_factory=dict)
    """Map of gpu_id -> running subprocess."""
    subprocesses_lock: threading.Lock = field(default_factory=threading.Lock)


def _build_worker_args(
        manager_cfg: LargeScaleAnnotationConfig,
        annotator_config_path: Path,
        shard_repo_id: Optional[str],
        shard_revision: Optional[str],
        task: Task,
        tasks_dir: Path,
) -> list[str]:
    """Build the CLI args for worker.py for a single task (matching slurm.py:304-334)."""
    task_dir = tasks_dir / task.task_dir_name
    task_ids_file = task_dir / (
        "task_shard.json" if task.shard_filename is not None else "task_ids.json"
    )
    output_dir = task_dir / "output"

    args = [
        f"--annotator_type={manager_cfg.annotator_type.name}",
        f"--annotator_config_path={annotator_config_path}",
        f"--dataset.name={manager_cfg.dataset.name}",
        f"--dataset.split={manager_cfg.dataset.split}",
        f"--dataset.text_column={manager_cfg.dataset.text_column}",
    ]
    if manager_cfg.dataset.subset is not None:
        args.append(f"--dataset.subset={manager_cfg.dataset.subset}")
    if manager_cfg.dataset.id_column is not None:
        args.append(f"--dataset.id_column={manager_cfg.dataset.id_column}")
    if manager_cfg.save_every_n is not None:
        args.append(f"--save_every_n={manager_cfg.save_every_n}")
    args.append(f"--save_full_responses={manager_cfg.save_full_responses}")
    args.append(f"--cache_max_shard_size_bytes={manager_cfg.cache_max_shard_size_bytes}")

    if manager_cfg.shard_mode:
        args.append("--shard_mode=True")
        args.append(f"--repo_id={shard_repo_id}")
        args.append(f"--revision={shard_revision}")

    if not manager_cfg.dataset.add_unique_ids:
        args.append("--dataset.add_unique_ids=False")

    args.append(f"--task_ids_file={task_ids_file}")
    args.append(f"--output_dir={output_dir}")
    return args


def _find_next_task(
        state_file: Path,
        tasks_dir: Path,
        owner: str,
) -> Optional[Task]:
    """Reload state from disk, then find and claim the next LOCAL task.

    The manager pre-assigns tasks to LOCAL via ``local_pool_size``. We only
    ever pick from that pool. The manager never submits LOCAL tasks to slurm,
    so there is no cross-process race; claim files serialize work among our
    own GPU threads.

    Reloads ``manager_state.json`` on every call so the consumer picks up
    manager-side pool refills and LOCAL->COMPLETED transitions without
    needing a restart. Never mutates state.json.
    """
    with _CLAIM_LOCK:
        state = PersistentState(state_file)
        for task in state.tasks.values():
            if task.status != TaskStatus.LOCAL:
                continue
            task_dir = tasks_dir / task.task_dir_name
            if is_task_output_complete(task_dir):
                # Manager will flip this to COMPLETED on its next reconcile.
                continue
            if has_fresh_claim(task_dir):
                continue
            if try_claim_task(task_dir, owner):
                return task
        return None


def _has_work_remaining(state_file: Path, max_retry_count: int) -> bool:
    """Return True if there is any work still pending, in-flight, or retryable.

    Reloads state from disk so the caller sees the latest manager view.
    """
    state = PersistentState(state_file)
    return bool(
        state.get_pending_tasks()
        or state.get_retryable_tasks(max_retry_count)
        or state.get_in_flight_tasks()
    )


def _heartbeat_loop(
        task_dir: Path,
        interval: float,
        stop_event: threading.Event,
) -> None:
    """Periodically refresh the heartbeat until stop_event is set."""
    while not stop_event.is_set():
        refresh_heartbeat(task_dir)
        # Wait() returns True on set, letting us exit promptly on stop.
        if stop_event.wait(interval):
            return


def _run_worker_subprocess(
        cs: _ConsumerState,
        gpu_id: int,
        task: Task,
        args: list[str],
) -> int:
    """Launch the worker subprocess for a task on a specific GPU. Returns exit code."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Isolate torch/vLLM/flashinfer compilation caches per GPU, mirroring the
    # SLURM script's per-job isolation (slurm.py:419-422).
    gpu_cache_dir = cs.cache_workspace / f"gpu_{gpu_id}"
    gpu_cache_dir.mkdir(parents=True, exist_ok=True)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(gpu_cache_dir / "torch_inductor_cache")
    env["VLLM_CACHE_ROOT"] = str(gpu_cache_dir / "vllm_cache")
    env["FLASHINFER_CACHE_DIR"] = str(gpu_cache_dir / "flashinfer_cache")
    env["FLASHINFER_JIT_DIR"] = str(gpu_cache_dir / "flashinfer_cache")

    cmd = ["uv", "run", str(WORKER_SCRIPT)] + args
    logger.info(f"[gpu={gpu_id}] Launching worker for {task.task_id}: {' '.join(cmd)}")

    proc = subprocess.Popen(cmd, env=env, cwd=str(REPO_ROOT))
    with cs.subprocesses_lock:
        cs.subprocesses[gpu_id] = proc

    try:
        return proc.wait()
    finally:
        with cs.subprocesses_lock:
            cs.subprocesses.pop(gpu_id, None)


def _worker_thread(
        cs: _ConsumerState,
        config: LocalConsumerConfig,
        manager_cfg: LargeScaleAnnotationConfig,
        annotator_config_path: Path,
        shard_repo_id: Optional[str],
        shard_revision: Optional[str],
        state_file: Path,
        tasks_dir: Path,
        gpu_id: int,
        owner: str,
) -> None:
    """Per-GPU worker loop: claim tasks, run them, release claim, repeat.

    This function never writes to manager_state.json; the manager observes
    the ``_COMPLETE`` marker during reconcile and updates state itself.
    """
    logger.info(f"[gpu={gpu_id}] Worker thread starting")

    while not cs.shutdown.is_set():
        if not state_file.exists():
            logger.warning(
                f"[gpu={gpu_id}] State file {state_file} disappeared mid-run — exiting cleanly"
            )
            return
        task = _find_next_task(state_file, tasks_dir, owner)
        if task is None:
            # Check if there's anything left to do at all (re-reading from disk).
            if not _has_work_remaining(state_file, manager_cfg.max_retry_count):
                logger.info(f"[gpu={gpu_id}] No tasks left, exiting")
                return
            if cs.shutdown.wait(config.poll_interval_seconds):
                return
            continue

        task_dir = tasks_dir / task.task_dir_name
        with cs.held_tasks_lock:
            cs.held_tasks[gpu_id] = task_dir

        logger.info(f"[gpu={gpu_id}] Claimed task {task.task_id} (hash={task.task_hash})")

        # Start heartbeat thread.
        stop_heartbeat = threading.Event()
        hb_thread = threading.Thread(
            target=_heartbeat_loop,
            args=(task_dir, config.heartbeat_interval_seconds, stop_heartbeat),
            daemon=True,
        )
        hb_thread.start()

        args = _build_worker_args(
            manager_cfg, annotator_config_path, shard_repo_id, shard_revision,
            task, tasks_dir,
        )
        exit_code = 1
        try:
            exit_code = _run_worker_subprocess(cs, gpu_id, task, args)
        except Exception as e:
            logger.exception(f"[gpu={gpu_id}] Worker subprocess raised: {e}")
            exit_code = 1
        finally:
            stop_heartbeat.set()
            hb_thread.join(timeout=5)

        # Release the claim regardless of outcome. With manager-assigned LOCAL
        # pool, the task stays LOCAL until a subsequent claim picks it up and
        # succeeds (or the manager is restarted with demote_local_on_startup).
        # On success, the manager flips LOCAL->COMPLETED on its next reconcile
        # after observing _COMPLETE.
        if exit_code == 0 and is_task_output_complete(task_dir):
            logger.info(f"[gpu={gpu_id}] Task {task.task_id} completed successfully")
        else:
            if exit_code == 0:
                err = "Worker exited 0 but _COMPLETE marker missing"
            else:
                err = f"Worker subprocess exited with code {exit_code}"
            logger.warning(f"[gpu={gpu_id}] Task {task.task_id} failed: {err}")
        release_claim(task_dir)

        with cs.held_tasks_lock:
            cs.held_tasks.pop(gpu_id, None)

    logger.info(f"[gpu={gpu_id}] Worker thread exiting")


def _install_signal_handlers(cs: _ConsumerState) -> None:
    """Install SIGINT/SIGTERM handlers that trigger clean shutdown."""
    def handler(signum, frame):
        if cs.shutdown.is_set():
            return
        logger.warning(f"Received signal {signum}, shutting down...")
        cs.shutdown.set()
        # Kill all running subprocesses immediately.
        with cs.subprocesses_lock:
            for gpu_id, proc in list(cs.subprocesses.items()):
                logger.warning(f"[gpu={gpu_id}] Terminating subprocess (pid={proc.pid})")
                try:
                    proc.terminate()
                except ProcessLookupError:
                    pass

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def _cleanup_on_shutdown(cs: _ConsumerState) -> None:
    """Release claims for all held tasks during shutdown.

    Never writes to manager_state.json. The task remains LOCAL (sticky) until
    another consumer claim retries it or the manager is restarted with
    ``demote_local_on_startup=True``; on subsequent completion the manager's
    reconcile pass flips LOCAL->COMPLETED via the ``_COMPLETE`` marker.
    """
    logger.info("Cleaning up held tasks...")
    with cs.held_tasks_lock:
        held = dict(cs.held_tasks)
    for gpu_id, task_dir in held.items():
        release_claim(task_dir)
        logger.info(f"[gpu={gpu_id}] Released task at {task_dir}")

    logger.info(f"Removing cache workspace: {cs.cache_workspace}")
    shutil.rmtree(cs.cache_workspace, ignore_errors=True)


@pyrallis.wrap()
def main(config: LocalConsumerConfig):
    with config.manager_config_path.open("r") as f:
        manager_cfg = pyrallis.load(LargeScaleAnnotationConfig, f)
        if config.override_save_every_n is not None:
            manager_cfg.save_every_n = config.override_save_every_n

    if manager_cfg.split_config is not None:
        logger.error(
            "local consumer does not yet support split_config; point at a "
            "single-split run or drop split_config"
        )
        sys.exit(1)

    tasks_dir = manager_cfg.base_output_dir / "tasks"
    state_file = manager_cfg.base_output_dir / "manager_state.json"
    annotator_config_path = manager_cfg.config_snapshot_path

    if not state_file.exists():
        logger.error(
            f"State file not found at {state_file}. "
            f"Start the manager first so tasks exist on disk."
        )
        sys.exit(1)

    if not annotator_config_path.exists():
        logger.error(
            f"the manager must have run at least once to create the snapshot at {annotator_config_path}"
        )
        sys.exit(1)

    if not WORKER_SCRIPT.exists():
        logger.error(f"Worker script not found at {WORKER_SCRIPT}")
        sys.exit(1)

    shard_repo_id: Optional[str] = None
    shard_revision: Optional[str] = None
    if manager_cfg.shard_mode:
        shard_repo_id, shard_revision = resolve_shard_repo_info(manager_cfg.dataset)
        logger.info(f"Resolved shard repo: {shard_repo_id}@{shard_revision[:12]}")

    # Log an initial snapshot of state for operator visibility. Subsequent
    # reads happen inside the worker loop via _find_next_task / _has_work_remaining.
    logger.info(f"Loaded state: {PersistentState(state_file).summary}")

    gpu_ids = config.gpu_ids if config.gpu_ids is not None else list(range(config.num_gpus))
    owner = f"local:{socket.gethostname()}:{os.getpid()}"
    logger.info(f"Owner={owner}, GPUs={gpu_ids}")

    cache_workspace = (
        TMP_DIR
        / f"local_consumer_{os.getpid()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    )
    cache_workspace.mkdir(parents=True, exist_ok=True)
    logger.info(f"Cache workspace: {cache_workspace}")

    cs = _ConsumerState(shutdown=threading.Event(), cache_workspace=cache_workspace)

    _install_signal_handlers(cs)

    threads = []
    for gpu_id in gpu_ids:
        t = threading.Thread(
            target=_worker_thread,
            args=(
                cs, config, manager_cfg, annotator_config_path,
                shard_repo_id, shard_revision,
                state_file, tasks_dir, gpu_id, owner,
            ),
            name=f"consumer-gpu-{gpu_id}",
            daemon=True,
        )
        t.start()
        threads.append(t)

    try:
        # Join with periodic wakeups to keep signals responsive on some platforms.
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=0.5)
    except KeyboardInterrupt:
        # Signal handler already triggered; fall through to cleanup.
        pass
    finally:
        cs.shutdown.set()
        # Give subprocesses a moment to exit after termination.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with cs.subprocesses_lock:
                if not cs.subprocesses:
                    break
            time.sleep(0.2)
        _cleanup_on_shutdown(cs)

    if state_file.exists():
        logger.info(f"Final state: {PersistentState(state_file).summary}")
    else:
        logger.info("Final state: state file no longer exists")


if __name__ == "__main__":
    main()
