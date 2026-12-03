#!/usr/bin/env python
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "loguru",
#   "pyrallis",
#   "tqdm",
#   "numpy>=2.0,<3",
# ]
# ///
"""Entry point for the distributed FAISS index-build manager.

Usage:
    uv run src/lmlm/index/large_scale_index/index_build_workers/run_manager.py \\
        --config_path config.yaml
"""

import sys
from pathlib import Path

# Prepend the repo's `src/` to sys.path so `consts` and `lmlm.*` resolve when
# running directly as a script (5 .parent calls:
# index_build_workers -> large_scale_index -> index -> lmlm -> src -> repo root).
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))

import pyrallis
from loguru import logger

from lmlm.index.large_scale_index.index_build_workers.config import (
    IndexBuildWorkersManagerConfig,
)
from lmlm.index.large_scale_index.index_build_workers.manager import run_manager


@pyrallis.wrap()
def main(config: IndexBuildWorkersManagerConfig) -> None:
    logger.info("Starting distributed FAISS index-build manager")
    logger.info(f"Trained index dir:    {config.trained_index_dir}")
    logger.info(f"Embeddings base dir:  {config.embeddings_base_dir}")
    logger.info(f"Output base dir:      {config.output_base_dir}")
    logger.info(f"max_vectors_per_task: {config.max_vectors_per_task:,}")
    logger.info(
        f"add_on_gpu: {config.add_on_gpu}, gpu_ids: {config.gpu_ids}, "
        f"use_float16: {config.use_float16}, use_cuvs: {config.use_cuvs}"
    )
    logger.info(
        f"min_vectors_per_add: {config.min_vectors_per_add:,}, "
        f"num_loading_threads: {config.num_loading_threads}, "
        f"use_flat_ivf_build: {config.use_flat_ivf_build}"
    )
    logger.info(f"Slurm resources: {len(config.slurm_resources)} resource configurations")
    for name, res in config.slurm_resources.items():
        logger.info(
            f"  [{name}] partitions={res.partitions} gpus={res.gpu_types} x{res.num_gpus} "
            f"(max_array={res.max_array_size}, max_concurrent={res.max_concurrent_tasks})"
        )

    run_manager(config)


if __name__ == "__main__":
    main()
