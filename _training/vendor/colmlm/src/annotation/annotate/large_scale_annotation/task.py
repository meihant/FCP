import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

from loguru import logger


class TaskStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PREEMPTED = "preempted"
    LOCAL = "local"


@dataclass
class Task:
    """A single annotation task representing a subset of IDs to annotate.
    
    sample_ids are stored separately in each task's directory (task_ids.json) to keep
    the state file small. Use get_sample_ids(tasks_dir) to load them when needed.
    """
    task_id: str
    task_hash: str
    _sample_ids: Optional[list[str]] = None
    shard_filename: Optional[str] = None
    start_row: Optional[int] = None
    end_row: Optional[int] = None
    status: TaskStatus = TaskStatus.PENDING
    slurm_job_id: Optional[str] = None
    resource_key: Optional[str] = None
    retry_count: int = 0
    error_message: Optional[str] = None

    @property
    def task_dir_name(self) -> str:
        """Directory name for this task's outputs, based on its content hash."""
        return self.task_hash

    @property
    def sample_ids(self) -> Optional[list[str]]:
        """Return cached sample_ids if available."""
        return self._sample_ids

    @sample_ids.setter
    def sample_ids(self, value: list[str]) -> None:
        self._sample_ids = value

    def get_sample_ids(self, tasks_dir: Path) -> list[str]:
        """Get sample IDs, loading from disk if not cached.

        Raises ValueError for shard-mode tasks which don't have sample IDs.
        """
        if self.shard_filename is not None:
            raise ValueError(
                f"Task {self.task_id} is a shard-mode task "
                f"(shard={self.shard_filename}, rows [{self.start_row}, {self.end_row})) "
                f"and does not have sample IDs. Use shard_filename/start_row/end_row instead."
            )
        if self._sample_ids is None:
            ids_file = tasks_dir / self.task_dir_name / "task_ids.json"
            self._sample_ids = read_task_ids_file(ids_file)
        return self._sample_ids

    def to_dict(self) -> dict:
        d = {
            "task_id": self.task_id,
            "task_hash": self.task_hash,
            "status": self.status.value,
            "slurm_job_id": self.slurm_job_id,
            "resource_key": self.resource_key,
            "retry_count": self.retry_count,
            "error_message": self.error_message,
        }
        if self.shard_filename is not None:
            d["shard_filename"] = self.shard_filename
            d["start_row"] = self.start_row
            d["end_row"] = self.end_row
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        return cls(
            task_id=data["task_id"],
            task_hash=data["task_hash"],
            _sample_ids=data.get("sample_ids"),  # backward compat: load if present
            shard_filename=data.get("shard_filename"),
            start_row=data.get("start_row"),
            end_row=data.get("end_row"),
            status=TaskStatus(data["status"]),
            slurm_job_id=data.get("slurm_job_id"),
            resource_key=data.get("resource_key"),
            retry_count=data.get("retry_count", 0),
            error_message=data.get("error_message"),
        )


def compute_task_hash(annotator_config_hash: str, sample_ids: list[str]) -> str:
    """Compute a deterministic hash for a task based on annotator config and IDs.

    This ensures the same task always maps to the same output directory,
    even across different manager runs or slurm job IDs.
    """
    content = json.dumps({
        "annotator_config_hash": annotator_config_hash,
        "sample_ids": sorted(sample_ids),
    }, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def compute_annotator_config_hash(config_path: Path) -> str:
    """Compute a hash of the annotator config file contents."""
    content = config_path.read_text()
    return hashlib.sha256(content.encode()).hexdigest()


def split_ids_into_tasks(
        all_ids: list[str],
        ids_per_task: int,
        annotator_config_hash: str,
) -> list[Task]:
    """Split a list of sample IDs into tasks.

    Args:
        all_ids: All sample IDs to annotate.
        ids_per_task: Number of IDs per task.
        annotator_config_hash: Hash of the annotator config for deterministic task hashing.

    Returns:
        List of Task objects, each containing a subset of IDs.
    """
    tasks = []
    for i in range(0, len(all_ids), ids_per_task):
        chunk_ids = all_ids[i:i + ids_per_task]
        task_hash = compute_task_hash(annotator_config_hash, chunk_ids)
        task = Task(
            task_id=f"task_{i // ids_per_task:05d}",
            task_hash=task_hash,
            _sample_ids=chunk_ids,
        )
        tasks.append(task)

    logger.info(f"Split {len(all_ids)} IDs into {len(tasks)} tasks of up to {ids_per_task} IDs each")
    return tasks


def write_task_ids_file(task: Task, task_dir: Path) -> Path:
    """Write the task's sample IDs to a JSON file in the task directory."""
    task_dir.mkdir(parents=True, exist_ok=True)
    ids_file = task_dir / "task_ids.json"
    with ids_file.open("w") as f:
        json.dump({"task_id": task.task_id, "sample_ids": task.sample_ids}, f)
    return ids_file


def read_task_ids_file(ids_file: Path) -> list[str]:
    """Read sample IDs from a task IDs file."""
    with ids_file.open("r") as f:
        data = json.load(f)
    return data["sample_ids"]


def compute_shard_task_hash(annotator_config_hash: str, shard_filename: str, start_row: int, end_row: int) -> str:
    """Compute a deterministic hash for a shard-based task.

    Uses the shard filename and row range instead of sample IDs.
    """
    content = json.dumps({
        "annotator_config_hash": annotator_config_hash,
        "shard_filename": shard_filename,
        "start_row": start_row,
        "end_row": end_row,
    }, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def split_shards_into_tasks(
        shard_row_counts: list[tuple[str, int]],
        rows_per_task: int,
        annotator_config_hash: str,
        max_samples: Optional[int] = None,
) -> list[Task]:
    """Split shard row ranges into contiguous tasks.

    Each task references exactly one shard file with a (shard_filename, start_row, end_row)
    range. Tasks do not span multiple shards.

    Args:
        shard_row_counts: List of (shard_filename, num_rows) tuples.
        rows_per_task: Maximum number of rows per task.
        annotator_config_hash: Hash of the annotator config for deterministic task hashing.
        max_samples: If set, stop creating tasks after this many total rows.

    Returns:
        List of Task objects with shard fields populated.
    """
    tasks = []
    total_rows_assigned = 0
    task_index = 0

    for shard_filename, num_rows in shard_row_counts:
        shard_offset = 0
        while shard_offset < num_rows:
            remaining_in_shard = num_rows - shard_offset
            chunk_size = min(rows_per_task, remaining_in_shard)

            if max_samples is not None:
                remaining_budget = max_samples - total_rows_assigned
                if remaining_budget <= 0:
                    break
                chunk_size = min(chunk_size, remaining_budget)

            start_row = shard_offset
            end_row = shard_offset + chunk_size

            task_hash = compute_shard_task_hash(
                annotator_config_hash, shard_filename, start_row, end_row,
            )
            task = Task(
                task_id=f"task_{task_index:05d}",
                task_hash=task_hash,
                shard_filename=shard_filename,
                start_row=start_row,
                end_row=end_row,
            )
            tasks.append(task)
            task_index += 1
            shard_offset = end_row
            total_rows_assigned += chunk_size

        if max_samples is not None and total_rows_assigned >= max_samples:
            break

    total_rows = sum(rc for _, rc in shard_row_counts)
    effective_total = min(total_rows, max_samples) if max_samples is not None else total_rows
    logger.info(
        f"Split {effective_total} rows across {len(shard_row_counts)} shards into "
        f"{len(tasks)} tasks of up to {rows_per_task} rows each"
    )
    return tasks


def write_task_shard_file(task: Task, task_dir: Path) -> Path:
    """Write shard-mode task specification to a JSON file in the task directory."""
    task_dir.mkdir(parents=True, exist_ok=True)
    spec_file = task_dir / "task_shard.json"
    with spec_file.open("w") as f:
        json.dump({
            "task_id": task.task_id,
            "shard_filename": task.shard_filename,
            "start_row": task.start_row,
            "end_row": task.end_row,
        }, f)
    return spec_file


def read_task_shard_file(spec_file: Path) -> tuple[str, int, int]:
    """Read shard-mode task specification from a JSON file.

    Returns:
        Tuple of (shard_filename, start_row, end_row).
    """
    with spec_file.open("r") as f:
        data = json.load(f)
    return data["shard_filename"], data["start_row"], data["end_row"]


def is_task_output_complete(task_dir: Path) -> bool:
    """Check if a task's output directory indicates completion.

    A task is considered complete if its output directory contains
    an annotations subdirectory with at least one shard file, and a
    completion marker file.
    """
    marker = task_dir / "output" / "_COMPLETE"
    return marker.exists()


def mark_task_complete(task_dir: Path) -> None:
    """Write a completion marker to the task's output directory."""
    output_dir = task_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "_COMPLETE"
    marker.touch()
