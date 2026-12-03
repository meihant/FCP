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
"""
Entry point for the large-scale embedding manager.

Usage:
    uv run src/lmlm/index/large_scale_index/embedding_workers/run_manager.py --config_path config.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))

import pyrallis
from loguru import logger

from lmlm.index.large_scale_index.embedding_workers.config import LargeScaleIndexConfig
from lmlm.index.large_scale_index.embedding_workers.manager import run_manager


@pyrallis.wrap()
def main(config: LargeScaleIndexConfig):
    logger.info("Starting large-scale embedding manager")
    logger.info(f"Mode: {config.mode.value}")
    logger.info(f"Annotations base dir: {config.annotations_base_dir}")
    logger.info(f"Output base dir: {config.output_base_dir}")
    logger.info(f"Embedding dtype: {config.embedding_dtype}")
    if config.asker is not None:
        logger.info(f"Asker encoder: {config.asker.encoder_model_name}")
    elif config.retriever is not None:
        logger.info(f"Retriever model: {config.retriever.model_path}")
    logger.info(f"Slurm resources: {len(config.slurm_resources)} resource configurations")
    for name, res in config.slurm_resources.items():
        logger.info(
            f"  [{name}] partitions={res.partitions} gpus={res.gpu_types} x{res.num_gpus} "
            f"(max_array={res.max_array_size}, max_concurrent={res.max_concurrent_tasks})"
        )

    run_manager(config)


if __name__ == "__main__":
    main()
