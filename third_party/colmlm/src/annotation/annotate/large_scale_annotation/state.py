import json
import shutil
from pathlib import Path
from typing import Optional

from loguru import logger

from annotation.annotate.large_scale_annotation.task import Task, TaskStatus


class PersistentState:
    """Persistent state manager for tracking annotation tasks across manager restarts.

    State is stored as a JSON file on disk. The state file is atomically updated
    (write to temp, then rename) to avoid corruption if the manager is killed mid-write.
    """

    def __init__(self, state_file: Path):
        self.state_file = state_file
        self._tasks: dict[str, Task] = {}
        self._load()

    def _load(self) -> None:
        """Load state from disk if it exists."""
        if not self.state_file.exists():
            return

        try:
            with self.state_file.open("r") as f:
                data = json.load(f)
            for task_data in data.get("tasks", []):
                task = Task.from_dict(task_data)
                self._tasks[task.task_id] = task
            logger.info(f"Loaded state with {len(self._tasks)} tasks from {self.state_file}")
        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to load state file {self.state_file}: {e}. Starting fresh.")
            self._tasks = {}

    def save(self) -> None:
        """Atomically save state to disk."""
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = self.state_file.with_suffix(".json.tmp")
        data = {
            "tasks": [task.to_dict() for task in self._tasks.values()],
        }
        with tmp_file.open("w") as f:
            json.dump(data, f, indent=2)
        shutil.move(str(tmp_file), str(self.state_file))

    @property
    def tasks(self) -> dict[str, Task]:
        return self._tasks

    def set_tasks(self, tasks: list[Task]) -> None:
        """Initialize tasks. Only adds tasks not already present in state (for resume)."""
        existing_ids = set(self._tasks.keys())
        added = 0
        for task in tasks:
            if task.task_id not in existing_ids:
                self._tasks[task.task_id] = task
                added += 1
        if added:
            logger.info(f"Added {added} new tasks to state (had {len(existing_ids)} existing)")
            self.save()

    def _apply_task_update(
            self,
            task_id: str,
            status: TaskStatus,
            slurm_job_id: Optional[str] = None,
            resource_key: Optional[str] = None,
            error_message: Optional[str] = None,
    ) -> None:
        """Apply a status update to a task in memory (does not save)."""
        task = self._tasks[task_id]
        task.status = status
        if slurm_job_id is not None:
            task.slurm_job_id = slurm_job_id
        if resource_key is not None:
            task.resource_key = resource_key
        if error_message is not None:
            task.error_message = error_message
        if status == TaskStatus.FAILED:
            task.retry_count += 1
        if status == TaskStatus.PREEMPTED:
            task.error_message = None

    def update_task_status(
            self,
            task_id: str,
            status: TaskStatus,
            slurm_job_id: Optional[str] = None,
            resource_key: Optional[str] = None,
            error_message: Optional[str] = None,
    ) -> None:
        """Update a task's status and optionally its slurm job ID."""
        self._apply_task_update(task_id, status, slurm_job_id, resource_key, error_message)
        self.save()

    def update_tasks_status_batch(
            self,
            task_ids: list[str],
            status: TaskStatus,
    ) -> None:
        """Update multiple tasks to the same status in a single save operation."""
        for task_id in task_ids:
            self._apply_task_update(task_id, status)
        self.save()

    def get_tasks_by_status(self, status: TaskStatus) -> list[Task]:
        return [t for t in self._tasks.values() if t.status == status]

    def get_queued_count_by_resource(self, resource_key: str) -> int:
        """Count tasks that are submitted or running for a specific resource configuration."""
        return sum(
            1 for t in self._tasks.values()
            if t.resource_key == resource_key
            and t.status in (TaskStatus.SUBMITTED, TaskStatus.RUNNING)
        )

    def get_pending_tasks(self) -> list[Task]:
        """Get tasks that are ready to be submitted (pending or preempted)."""
        return [
            t for t in self._tasks.values()
            if t.status in (TaskStatus.PENDING, TaskStatus.PREEMPTED)
        ]

    def get_retryable_tasks(self, max_retry_count: int) -> list[Task]:
        """Get failed tasks that haven't exceeded the retry limit."""
        return [
            t for t in self._tasks.values()
            if t.status == TaskStatus.FAILED and t.retry_count <= max_retry_count
        ]

    def get_in_flight_tasks(self) -> list[Task]:
        """Get tasks that are currently submitted, running in slurm, or
        being worked on by a local consumer."""
        return [
            t for t in self._tasks.values()
            if t.status in (TaskStatus.SUBMITTED, TaskStatus.RUNNING, TaskStatus.LOCAL)
        ]

    def all_arrays_saturated_for_resource(self, resource_key: str) -> bool:
        """Check if all active job arrays for a resource are saturated.

        An array is saturated when none of its tasks are in SUBMITTED status,
        meaning it will only consume fewer nodes over time as RUNNING tasks
        complete. Returns True if there are no active arrays or all are saturated.
        """
        return not any(
            t for t in self._tasks.values()
            if t.resource_key == resource_key and t.status == TaskStatus.SUBMITTED
        )

    def get_running_count_for_resource(self, resource_key: str) -> int:
        """Count tasks currently RUNNING for a specific resource."""
        return sum(
            1 for t in self._tasks.values()
            if t.resource_key == resource_key and t.status == TaskStatus.RUNNING
        )

    def get_unsaturated_base_job_ids_for_resource(self, resource_key: str) -> set[str]:
        """Get base SLURM job IDs that still have SUBMITTED tasks for a resource."""
        base_ids = set()
        for t in self._tasks.values():
            if (t.resource_key == resource_key
                    and t.status == TaskStatus.SUBMITTED
                    and t.slurm_job_id):
                base_ids.add(t.slurm_job_id.split("_")[0])
        return base_ids

    def get_running_count_in_arrays(self, base_job_ids: set[str], resource_key: str) -> int:
        """Count RUNNING tasks belonging to specific job arrays on a resource."""
        return sum(
            1 for t in self._tasks.values()
            if (t.resource_key == resource_key
                and t.status == TaskStatus.RUNNING
                and t.slurm_job_id
                and t.slurm_job_id.split("_")[0] in base_job_ids)
        )

    @property
    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for task in self._tasks.values():
            counts[task.status.value] = counts.get(task.status.value, 0) + 1
        counts["total"] = len(self._tasks)
        return counts
