"""
Run manager for large-scale embedding via slurm job arrays.

Orchestrates task submission as job arrays, monitors progress, distributes
work across resource configurations, and supports resume after being killed.

Each task corresponds to one 'annotations' directory (super-shard). The worker
embeds all shards within the directory and saves results to a mirrored output path.
"""

from __future__ import annotations

from functools import partial

import pyrallis
from loguru import logger

from lmlm.index.encoder_config import ENCODER_CONFIG_FILENAME
from lmlm.index.large_scale_index.embedding_workers.config import LargeScaleIndexConfig, SlurmResourceSpec
from lmlm.index.large_scale_index.embedding_workers.manager_utils import run_manager_loop
from lmlm.index.large_scale_index.embedding_workers.slurm import submit_job_array
from lmlm.index.large_scale_index.embedding_workers.task import (
    Task,
    get_output_dir_for_task,
)


def _submit_embedding_array(
        config: LargeScaleIndexConfig,
        tasks: list[Task],
        resource: SlurmResourceSpec,
        commit_hash: str,
        max_concurrent_override: int | None = None,
) -> str | None:
    return submit_job_array(
        tasks, config, resource, commit_hash,
        max_concurrent_override=max_concurrent_override,
    )


def _persist_asker_encoder_spec(config: LargeScaleIndexConfig) -> None:
    """Write the asker encoder spec to ``output_base_dir`` so build_index can copy it.

    No-op for non-asker (retriever) modes.
    """
    if config.asker is None:
        return
    config.output_base_dir.mkdir(parents=True, exist_ok=True)
    out = config.output_base_dir / ENCODER_CONFIG_FILENAME
    with out.open("w") as f:
        pyrallis.dump(config.asker, f)
    logger.info(f"Persisted asker encoder spec to {out}")


def run_manager(config: LargeScaleIndexConfig) -> None:
    """Main entry point for the embedding manager.

    Discovers annotation directories, creates tasks, submits them to SLURM,
    and monitors their progress until all are complete or permanently failed.
    """
    _persist_asker_encoder_spec(config)
    run_manager_loop(
        config,
        submit_fn=partial(_submit_embedding_array, config),
        get_output_dir=get_output_dir_for_task,
        progress_desc="Embedding progress",
        completion_banner="LARGE-SCALE EMBEDDING COMPLETE",
    )
