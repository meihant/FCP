"""Manager for distributed FAISS index build via Slurm job arrays.

Reuses the core orchestration logic from ``embedding_workers.manager_utils``
(``run_manager_loop``) via its optional ``discover_tasks`` hook; only
supplies the index-build-specific discovery, submit function, and
output-dir mapping.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

from loguru import logger

from lmlm.index.large_scale_index.embedding_workers.manager_utils import run_manager_loop
from lmlm.index.large_scale_index.index_build_workers.config import (
    IndexBuildWorkersManagerConfig,
)
from lmlm.index.large_scale_index.index_build_workers.slurm import submit_job_array
from lmlm.index.large_scale_index.index_build_workers.task import (
    count_vectors_in_super_shard,
    create_tasks_from_groups,
    discover_super_shard_dirs,
    get_output_dir_for_task,
    group_super_shards_by_vector_budget,
)


def run_manager(config: IndexBuildWorkersManagerConfig) -> None:
    """Main entry point for the distributed FAISS index-build manager.

    Discovers super-shards, bin-packs them into tasks, submits them to
    SLURM via ``run_manager_loop`` (with the index-build-specific
    ``discover_tasks`` hook), and monitors progress until all tasks
    complete or permanently fail.
    """
    super_shards = discover_super_shard_dirs(config.embeddings_base_dir)
    if not super_shards:
        logger.warning(
            f"No completed super-shards (with _COMPLETE marker) found under "
            f"{config.embeddings_base_dir}"
        )
        return

    logger.info(f"Discovered {len(super_shards)} completed super-shards")

    counts = [count_vectors_in_super_shard(ss) for ss in super_shards]

    groups = group_super_shards_by_vector_budget(
        super_shards, counts, config.max_vectors_per_task,
    )

    if groups:
        # Pair counts with super_shards by index to compute per-group totals
        # without repeated list.index() scans.
        ss_to_count = {p: n for p, n in zip(super_shards, counts)}
        group_sizes = [sum(ss_to_count[p] for p in g) for g in groups]
        logger.info(
            f"Grouped into {len(groups)} tasks "
            f"(vectors/task: min={min(group_sizes):,}, max={max(group_sizes):,}, "
            f"total={sum(group_sizes):,})"
        )

    tasks = create_tasks_from_groups(groups)
    if not tasks:
        return
    super_shard_groups: dict[str, list[Path]] = {
        t.task_id: g for t, g in zip(tasks, groups)
    }

    # Persist the grouping so a human (or the merge script) can later inspect
    # which super-shards a given task consumed.
    config.manifests_dir.mkdir(parents=True, exist_ok=True)
    groups_path = config.manifests_dir / "super_shard_groups.json"
    with groups_path.open("w") as f:
        json.dump(
            {tid: [str(p) for p in paths] for tid, paths in super_shard_groups.items()},
            f, indent=2,
        )
    logger.info(f"Persisted super-shard groups to {groups_path}")

    # ``submit_job_array`` accepts (config, super_shard_groups, tasks, resource,
    # commit_hash, max_concurrent_override); binding the first two yields the
    # ``SubmitFn`` signature expected by ``run_manager_loop``.
    submit_fn = partial(submit_job_array, config, super_shard_groups)

    # The discover_tasks closure just returns the already-computed list.
    # ``run_manager_loop`` calls it once. Re-running discovery on every
    # retry would be wasted work and could produce inconsistent groupings.
    run_manager_loop(
        config,
        submit_fn=submit_fn,
        get_output_dir=get_output_dir_for_task,
        progress_desc="Index build progress",
        completion_banner="DISTRIBUTED INDEX BUILD COMPLETE",
        discover_tasks=lambda _cfg: tasks,
    )
