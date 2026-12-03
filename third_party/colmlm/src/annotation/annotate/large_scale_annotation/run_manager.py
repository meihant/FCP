#!/usr/bin/env python
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "datasets",
#   "loguru",
#   "pyrallis",
#   "tqdm",
# ]
# ///
"""
Entry point for the large-scale annotation manager.

Usage:
    uv run src/annotation/annotate/large_scale_annotation/run_manager.py --config_path config.yaml
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import pyrallis
from loguru import logger

from annotation.annotate.large_scale_annotation.config import LargeScaleAnnotationConfig
from annotation.annotate.large_scale_annotation.manager import run_manager


@pyrallis.wrap()
def main(config: LargeScaleAnnotationConfig):
    logger.info("Starting large-scale annotation manager")
    logger.info(f"Annotator type: {config.annotator_type.value}")
    logger.info(f"Annotator config: {config.annotator_config_path}")
    logger.info(f"Dataset: {config.dataset.name} (split={config.dataset.split})")
    logger.info(f"IDs per task: {config.ids_per_task}")
    logger.info(f"Output: {config.base_output_dir}")
    if config.split_config is not None:
        logger.info(f"Splits: {list(config.split_config.split_files.keys())}")
        logger.info(f"  IDs are post-unique-ids: {config.split_config.ids_are_post_unique_ids}")
    if config.shuffle_before_sharding:
        logger.info(f"Shuffle enabled (seed={config.shuffle_seed})")
    logger.info(f"Slurm resources: {len(config.slurm_resources)} resource configurations")
    for name, res in config.slurm_resources.items():
        logger.info(
            f"  [{name}] partitions={res.partitions} gpus={res.gpu_types} x{res.num_gpus} "
            f"(max_array={res.max_array_size}, max_concurrent={res.max_concurrent_tasks})"
        )

    run_manager(config)


if __name__ == "__main__":
    main()
