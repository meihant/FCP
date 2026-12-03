"""Task discovery and management for large-scale embedding.

A task corresponds to a single 'annotations' directory (super-shard).
Each shard file within it is an atomic micro-task.
"""

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

ANNOTATIONS_DIR_NAME = "annotations"
EMBEDDINGS_DIR_NAME = "embeddings"
VECTORS_SUFFIX = "_vectors.npy"
ENTRIES_SUFFIX = "_entries.jsonl"


class TaskStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PREEMPTED = "preempted"


@dataclass
class Task:
    """A single embedding task representing one annotations directory (super-shard).

    The task processes all shards in the annotations directory and saves
    embeddings to the corresponding output directory.
    """
    task_id: str
    task_hash: str
    relative_path: str
    """Relative path from annotations_base_dir to the 'annotations' directory."""
    status: TaskStatus = TaskStatus.PENDING
    slurm_job_id: Optional[str] = None
    resource_key: Optional[str] = None
    retry_count: int = 0
    error_message: Optional[str] = None

    @property
    def task_dir_name(self) -> str:
        return self.task_hash

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_hash": self.task_hash,
            "relative_path": self.relative_path,
            "status": self.status.value,
            "slurm_job_id": self.slurm_job_id,
            "resource_key": self.resource_key,
            "retry_count": self.retry_count,
            "error_message": self.error_message,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        return cls(
            task_id=data["task_id"],
            task_hash=data["task_hash"],
            relative_path=data["relative_path"],
            status=TaskStatus(data["status"]),
            slurm_job_id=data.get("slurm_job_id"),
            resource_key=data.get("resource_key"),
            retry_count=data.get("retry_count", 0),
            error_message=data.get("error_message"),
        )


def compute_task_hash(relative_path: str) -> str:
    """Compute a deterministic hash for a task based on its relative path."""
    content = json.dumps({"relative_path": relative_path}, sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def discover_annotation_dirs(base_dir: Path) -> list[str]:
    """Find all 'annotations' directories under base_dir.

    Returns a sorted list of relative paths from base_dir to each
    annotations directory found.
    """
    results = []
    for path in sorted(base_dir.rglob(ANNOTATIONS_DIR_NAME)):
        if path.is_dir():
            rel = str(path.relative_to(base_dir))
            results.append(rel)
    return results


def get_shard_files(annotations_dir: Path) -> list[Path]:
    """List all shard JSONL files in an annotations directory."""
    return sorted(annotations_dir.glob("shard_*.jsonl"))


def get_output_dir_for_task(output_base_dir: Path, relative_path: str) -> Path:
    """Compute the output directory for a task, replacing 'annotations' with 'embeddings'."""
    parts = Path(relative_path).parts
    if parts and parts[-1] == ANNOTATIONS_DIR_NAME:
        output_rel = Path(*parts[:-1]) / EMBEDDINGS_DIR_NAME if len(parts) > 1 else Path(EMBEDDINGS_DIR_NAME)
    else:
        output_rel = Path(relative_path)
    return output_base_dir / output_rel


def shard_output_name(shard_filename: str) -> str:
    """Get the base name for output files from a shard filename.

    E.g. 'shard_0000.jsonl' -> 'shard_0000'
    """
    return Path(shard_filename).stem


def vectors_file_is_complete(vectors_path: Path) -> bool:
    """Return True iff ``vectors_path`` is a fully-written, loadable ``.npy``.

    Memory-maps the array (header read only, no full load): a truncated file
    raises because the declared shape needs more bytes than exist on disk. This
    is the exact condition that makes ``build_index``'s ``np.load(...).reshape``
    fail, so a truncated shard is reported incomplete and gets re-embedded
    instead of being silently skipped on resume.
    """
    if not vectors_path.exists():
        return False
    try:
        arr = np.load(vectors_path, mmap_mode="r")
        del arr
        return True
    except (ValueError, OSError, EOFError):
        return False


def is_shard_embedded(output_dir: Path, shard_filename: str) -> bool:
    """Check if a shard has already been embedded (complete vectors file exists)."""
    base = shard_output_name(shard_filename)
    return vectors_file_is_complete(output_dir / f"{base}{VECTORS_SUFFIX}")


def is_task_complete(output_dir: Path) -> bool:
    """Check if all shards in a task have been embedded."""
    marker = output_dir / "_COMPLETE"
    return marker.exists()


def mark_task_complete(output_dir: Path) -> None:
    """Write a completion marker to the task's output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "_COMPLETE"
    marker.touch()


def create_tasks_from_dirs(annotation_dirs: list[str]) -> list[Task]:
    """Create Task objects from discovered annotation directory paths."""
    tasks = []
    for idx, rel_path in enumerate(annotation_dirs):
        task_hash = compute_task_hash(rel_path)
        task = Task(
            task_id=f"task_{idx:05d}",
            task_hash=task_hash,
            relative_path=rel_path,
        )
        tasks.append(task)
    logger.info(f"Created {len(tasks)} tasks from {len(annotation_dirs)} annotation directories")
    return tasks
