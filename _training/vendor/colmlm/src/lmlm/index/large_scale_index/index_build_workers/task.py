"""Task discovery, grouping, and output-dir mapping for the distributed
FAISS index-build manager.

A task here corresponds to a *group* of super-shards (not a single
annotations dir like in ``embedding_workers``). Super-shards are
bin-packed greedily so the total vector count per task stays under
``max_vectors_per_task``; a super-shard is the atomic unit and is never
split. Tasks are identified by synthetic ``task_NNNNN`` ids.
"""

from pathlib import Path

from loguru import logger

from lmlm.index.large_scale_index.embedding_workers.task import (
    EMBEDDINGS_DIR_NAME,
    Task,
    compute_task_hash,
    is_task_complete,
)
from lmlm.index.large_scale_index.shard_discovery import discover_vector_shards


def discover_super_shard_dirs(base_dir: Path) -> list[Path]:
    """Find all ``embeddings`` leaf directories under ``base_dir``.

    Mirrors ``discover_annotation_dirs`` (embedding_workers/task.py) but for
    the ``embeddings`` leaf written by the embedding pipeline. Returns only
    super-shards with a ``_COMPLETE`` marker (i.e., ones whose embedding
    job actually finished). Skipped super-shards are logged as warnings.

    Returns absolute paths in lexicographic order.
    """
    results: list[Path] = []
    for path in sorted(base_dir.rglob(EMBEDDINGS_DIR_NAME)):
        if not path.is_dir():
            continue
        if is_task_complete(path):
            results.append(path.resolve())
        else:
            logger.warning(
                f"Skipping incomplete super-shard {path} (no _COMPLETE marker)"
            )
    return results


def count_vectors_in_super_shard(super_shard_dir: Path) -> int:
    """Count total vectors in a super-shard via numpy header reads only.

    Reuses ``discover_vector_shards`` from ``shard_discovery.py``, which
    reads only the numpy file header (``np.lib.format.read_magic`` +
    ``_read_array_header``) and never loads the array data.
    """
    shards = discover_vector_shards(super_shard_dir)
    return sum(s.num_vectors for s in shards)


def group_super_shards_by_vector_budget(
        super_shards: list[Path],
        counts: list[int],
        max_vectors_per_task: int,
) -> list[list[Path]]:
    """Greedy bin-pack super-shards into tasks under ``max_vectors_per_task``.

    A super-shard is atomic: never split across tasks. If a single
    super-shard's vector count exceeds the budget, it is emitted as its
    own (oversized) task with a warning.

    Args:
        super_shards: Absolute paths to super-shard ``embeddings`` dirs.
        counts: Vector count per super-shard, parallel to ``super_shards``.
        max_vectors_per_task: Per-task vector budget. Must be > 0.

    Returns:
        List of groups, where each group is a non-empty list of super-shard
        paths.
    """
    groups: list[list[Path]] = []
    current: list[Path] = []
    current_count = 0
    for ss, count in zip(super_shards, counts):
        if count > max_vectors_per_task:
            logger.warning(
                f"Super-shard {ss} has {count:,} vectors, "
                f"exceeding max_vectors_per_task={max_vectors_per_task:,}; "
                f"emitting as its own task."
            )
            if current:
                groups.append(current)
                current = []
                current_count = 0
            groups.append([ss])
            continue
        if current_count + count > max_vectors_per_task and current:
            groups.append(current)
            current = []
            current_count = 0
        current.append(ss)
        current_count += count
    if current:
        groups.append(current)
    return groups


def create_tasks_from_groups(groups: list[list[Path]]) -> list[Task]:
    """Synthesize a ``Task`` per super-shard group with ``task_NNNNN`` ids.

    Task ids are lexicographically sortable zero-padded strings matching
    the format used by ``create_tasks_from_dirs`` in
    ``embedding_workers/task.py``.
    """
    tasks: list[Task] = []
    for idx, _group in enumerate(groups):
        rel = f"task_{idx:05d}"
        tasks.append(Task(
            task_id=rel,
            task_hash=compute_task_hash(rel),
            relative_path=rel,
        ))
    logger.info(f"Created {len(tasks)} tasks from {len(groups)} super-shard groups")
    return tasks


def get_output_dir_for_task(output_base_dir: Path, relative_path: str) -> Path:
    """Output directory for a task: ``<output_base_dir>/shards/<relative_path>/``.

    Used both by ``run_manager_loop`` (via the ``get_output_dir`` callback)
    and by the manager's per-task SLURM-manifest writer.
    """
    return output_base_dir / "shards" / relative_path
